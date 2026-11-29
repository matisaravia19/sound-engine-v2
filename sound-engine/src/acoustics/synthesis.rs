//! Turns the traced band energy histogram into a time-domain pressure IR.
//!
//! Paths deposit energy per octave band at sample resolution. Pressure is the
//! square root of energy, taken once per arrival, then each band is filtered to
//! its frequency range and the bands are summed:
//! - Coherent energy (paths with exact delays: direct, mirror and edge paths)
//!   becomes impulses. Within each band, energy closer together than an
//!   eighth of that band's period forms one arrival, so an arrival spread
//!   over a few samples is not counted as several (sqrt is not additive).
//!   Each arrival takes its energy-weighted mean phase phi: a pulse x shifted
//!   by phi is x cos(phi) - H{x} sin(phi), with H the Hilbert transform, so
//!   arrivals without a phase stay positive impulses.
//! - Diffuse energy becomes noise: sqrt of each sample's energy with a random
//!   sign, so its band energies add up without spurious coherence.
//! - Bands are split by zero-phase complementary filters whose sum is exactly
//!   the identity, so an arrival with equal energy in every band stays a
//!   single impulse.

use super::IrSample;

/// Octave band centres in hertz carried by every path, shared with per-band
/// materials. Must match `BAND_CENTER_HZ` in the acoustic shaders.
pub(crate) const BAND_CENTER_HZ: [f32; BAND_COUNT] = crate::scene::BAND_CENTERS_HZ;

/// Number of frequency bands carried by every path.
pub(crate) const BAND_COUNT: usize = crate::scene::BAND_COUNT;

/// Energy kind of paths whose delay is exact; synthesized as impulses.
pub(crate) const ENERGY_COHERENT: usize = 0;

/// Energy kind of paths with a diffuse reflection; synthesized as noise.
pub(crate) const ENERGY_DIFFUSE: usize = 1;

/// Coherent energy times the cosine of its pressure phase.
pub(crate) const ENERGY_COHERENT_COS: usize = 2;

/// Coherent energy times the sine of its pressure phase.
pub(crate) const ENERGY_COHERENT_SIN: usize = 3;

/// Kinds stored per sample, channel and band.
pub(crate) const ENERGY_KINDS: usize = 4;

/// Output channels stored per sample; mono uses only the first.
pub(crate) const ENERGY_CHANNELS: usize = 2;

/// Floats per sample in the energy histogram: channels x kinds x bands.
pub(crate) const ENERGY_VALUES_PER_SAMPLE: usize = ENERGY_CHANNELS * ENERGY_KINDS * BAND_COUNT;

/// Index of one band energy in the histogram, matching `energyIndex` in the shaders.
pub(crate) fn energy_index(sample: usize, channel: usize, kind: usize, band: usize) -> usize {
    ((sample * ENERGY_CHANNELS + channel) * ENERGY_KINDS + kind) * BAND_COUNT + band
}

/// Synthesizes `sample_count` stereo pressure samples from a band energy
/// histogram laid out as [`energy_index`] describes.
pub(crate) fn synthesize(energy: &[f32], sample_count: usize, sample_rate: u32) -> Vec<IrSample> {
    assert!(energy.len() >= sample_count * ENERGY_VALUES_PER_SAMPLE);
    let mut samples = vec![IrSample::zero(); sample_count];
    for channel in 0..ENERGY_CHANNELS {
        let has_energy = (0..sample_count).any(|sample| {
            (0..2 * BAND_COUNT)
                .any(|offset| energy[energy_index(sample, channel, 0, 0) + offset] > 0.0)
        });
        if !has_energy {
            continue;
        }
        let bands: Vec<Vec<f32>> = (0..BAND_COUNT)
            .map(|band| band_pressure(energy, sample_count, sample_rate, channel, band))
            .collect();
        let pressure = combine_bands(&bands, sample_rate);
        for (sample, value) in samples.iter_mut().zip(pressure) {
            if channel == 0 {
                sample.left = value;
            } else {
                sample.right = value;
            }
        }
    }
    samples
}

/// Broadband pressure of one band, before band filtering.
fn band_pressure(
    energy: &[f32],
    sample_count: usize,
    sample_rate: u32,
    channel: usize,
    band: usize,
) -> Vec<f32> {
    let mut pressure = vec![0.0_f32; sample_count];
    let mut quadrature = vec![0.0_f32; sample_count];

    // Coherent arrivals: group energy within an eighth of this band's period,
    // anchored at the first sample of each group, and place one impulse at
    // the group's energy centroid, split into its in-phase and quadrature
    // parts by the group's mean phase. A group without phase data has phase 0.
    let width = ((sample_rate as f32 / (8.0 * BAND_CENTER_HZ[band])).round() as usize).max(1);
    let mut group_start = 0_usize;
    let mut group = Group::default();
    let flush = |pressure: &mut [f32], quadrature: &mut [f32], group: &Group| {
        if group.energy > 0.0 {
            let centroid = ((group.moment / group.energy).round() as usize).min(sample_count - 1);
            let amplitude = group.energy.sqrt();
            let norm = group.cos.hypot(group.sin);
            let (cos, sin) = if norm > 0.0 {
                (group.cos / norm, group.sin / norm)
            } else {
                (1.0, 0.0)
            };
            pressure[centroid] += (amplitude * cos) as f32;
            quadrature[centroid] += (amplitude * sin) as f32;
        }
    };
    for sample in 0..sample_count {
        let at = |kind| f64::from(energy[energy_index(sample, channel, kind, band)]);
        let value = at(ENERGY_COHERENT);
        if value <= 0.0 {
            continue;
        }
        if group.energy > 0.0 && sample >= group_start + width {
            flush(&mut pressure, &mut quadrature, &group);
            group = Group::default();
        }
        if group.energy == 0.0 {
            group_start = sample;
        }
        group.energy += value;
        group.moment += value * sample as f64;
        group.cos += at(ENERGY_COHERENT_COS);
        group.sin += at(ENERGY_COHERENT_SIN);
    }
    flush(&mut pressure, &mut quadrature, &group);
    subtract_hilbert(&mut pressure, &quadrature, sample_rate, band);

    // Diffuse arrivals: one random sign per sample and channel, shared by all
    // bands and independent of the trace seed, so averaging seeds keeps energy.
    for (sample, value) in pressure.iter_mut().enumerate() {
        let diffuse = energy[energy_index(sample, channel, ENERGY_DIFFUSE, band)];
        if diffuse > 0.0 {
            *value += noise_sign(sample, channel) * diffuse.sqrt();
        }
    }
    pressure
}

/// Coherent arrivals accumulated into one impulse.
#[derive(Default)]
struct Group {
    /// Summed energy.
    energy: f64,
    /// Summed energy times sample index, for the centroid.
    moment: f64,
    /// Summed energy times the cosine and sine of the phase.
    cos: f64,
    sin: f64,
}

/// Subtracts the Hilbert transform of the sparse `quadrature` impulses from
/// `pressure`. The kernel 2 / (pi n) for odd n maps cos to sin; it decays
/// slowly, so it is cut at eight periods of the band centre with a Hann
/// taper. The band filter applied afterwards hides the cut.
fn subtract_hilbert(pressure: &mut [f32], quadrature: &[f32], sample_rate: u32, band: usize) {
    let half_length = (8.0 * sample_rate as f32 / BAND_CENTER_HZ[band]).round() as usize;
    for (center, &value) in quadrature.iter().enumerate() {
        if value == 0.0 {
            continue;
        }
        for offset in (1..=half_length).step_by(2) {
            let taper =
                0.5 + 0.5 * (std::f64::consts::PI * offset as f64 / half_length as f64).cos();
            let tap = (taper * 2.0 / (std::f64::consts::PI * offset as f64)) as f32 * value;
            if let Some(after) = pressure.get_mut(center + offset) {
                *after -= tap;
            }
            if let Some(before) = center.checked_sub(offset).and_then(|i| pressure.get_mut(i)) {
                *before += tap;
            }
        }
    }
}

/// Sums band signals through complementary zero-phase filters.
///
/// With L_k the lowpass at the crossover between bands k-1 and k, band 0 is
/// filtered by L_1, band b by L_{b+1} - L_b and the top band by 1 - L_7.
/// Regrouping the sum by filter, sum_b H_b s_b = s_7 + sum_k L_k (s_{k-1} - s_k),
/// which needs one lowpass per crossover and is exactly s for equal bands.
fn combine_bands(bands: &[Vec<f32>], sample_rate: u32) -> Vec<f32> {
    let mut output = bands[BAND_COUNT - 1].clone();
    for crossover in 1..BAND_COUNT {
        let cutoff = (BAND_CENTER_HZ[crossover - 1] * BAND_CENTER_HZ[crossover]).sqrt();
        let mut difference: Vec<f32> = bands[crossover - 1]
            .iter()
            .zip(&bands[crossover])
            .map(|(lower, upper)| lower - upper)
            .collect();
        if difference.iter().all(|value| *value == 0.0) {
            continue;
        }
        zero_phase_lowpass(&mut difference, cutoff, sample_rate);
        for (out, value) in output.iter_mut().zip(difference) {
            *out += value;
        }
    }
    output
}

/// Second-order Butterworth lowpass applied forward and backward, which
/// cancels its phase. A cutoff near Nyquist leaves the signal unchanged.
fn zero_phase_lowpass(signal: &mut [f32], cutoff_hz: f32, sample_rate: u32) {
    let nyquist = 0.5 * sample_rate as f32;
    if cutoff_hz >= 0.95 * nyquist {
        return;
    }
    // Bilinear-transform biquad (RBJ cookbook) with Q = 1/sqrt(2).
    let omega = std::f64::consts::TAU * f64::from(cutoff_hz) / f64::from(sample_rate);
    let alpha = omega.sin() / std::f64::consts::SQRT_2;
    let cos_omega = omega.cos();
    let a0 = 1.0 + alpha;
    let b0 = (1.0 - cos_omega) / 2.0 / a0;
    let b1 = (1.0 - cos_omega) / a0;
    let b2 = b0;
    let a1 = -2.0 * cos_omega / a0;
    let a2 = (1.0 - alpha) / a0;
    let run = |values: &mut dyn Iterator<Item = &mut f32>| {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for value in values {
            let x0 = f64::from(*value);
            let y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            (x2, x1, y2, y1) = (x1, x0, y1, y0);
            *value = y0 as f32;
        }
    };
    run(&mut signal.iter_mut());
    run(&mut signal.iter_mut().rev());
}

/// Deterministic +-1 for a sample and channel, from an integer avalanche hash.
fn noise_sign(sample: usize, channel: usize) -> f32 {
    let mut value = (sample * ENERGY_CHANNELS + channel) as u32 ^ 0x5bd1_e995;
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^= value >> 16;
    if value & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

#[cfg(test)]
#[path = "../../tests/unit/acoustics/synthesis.rs"]
mod tests;
