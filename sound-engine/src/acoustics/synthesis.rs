//! Turns the traced amplitude histogram into a time-domain pressure IR.
//!
//! Every arrival adds its complex pressure per octave band into the sample of
//! its delay, so the histogram already is the IR, one complex signal per band.
//! Synthesis only turns each band into a real signal and sums the bands:
//! - A band value a = A e^(j phi) is a pulse x shifted by phi, which is
//!   x cos(phi) - H{x} sin(phi), with H the Hilbert transform. So a band's
//!   signal is its real part minus the Hilbert transform of its imaginary part.
//! - Bands are split by zero-phase complementary filters whose sum is exactly
//!   the identity, so an arrival with equal amplitude in every band stays a
//!   single impulse.

use super::IrSample;

/// Octave band centres in hertz carried by every path, shared with per-band
/// materials. Must match `BAND_CENTER_HZ` in the acoustic shaders.
pub(crate) const BAND_CENTER_HZ: [f32; BAND_COUNT] = crate::scene::BAND_CENTERS_HZ;

/// Number of frequency bands carried by every path.
pub(crate) const BAND_COUNT: usize = crate::scene::BAND_COUNT;

/// Part of a deposited amplitude holding its real values.
pub(crate) const AMPLITUDE_REAL: usize = 0;

/// Part of a deposited amplitude holding its imaginary values.
pub(crate) const AMPLITUDE_IMAGINARY: usize = 1;

/// Output channels stored per sample; mono uses only the first.
pub(crate) const AMPLITUDE_CHANNELS: usize = 2;

/// Floats per sample in the amplitude histogram: channels x parts x bands.
pub(crate) const AMPLITUDE_VALUES_PER_SAMPLE: usize = AMPLITUDE_CHANNELS * 2 * BAND_COUNT;

/// Index of one band value in the histogram, matching `amplitudeIndex` in the shaders.
pub(crate) fn amplitude_index(sample: usize, channel: usize, part: usize, band: usize) -> usize {
    ((sample * AMPLITUDE_CHANNELS + channel) * 2 + part) * BAND_COUNT + band
}

/// Synthesizes `sample_count` stereo pressure samples from a band amplitude
/// histogram laid out as [`amplitude_index`] describes.
pub(crate) fn synthesize(
    amplitude: &[f32],
    sample_count: usize,
    sample_rate: u32,
) -> Vec<IrSample> {
    assert!(amplitude.len() >= sample_count * AMPLITUDE_VALUES_PER_SAMPLE);
    let mut samples = vec![IrSample::zero(); sample_count];
    for channel in 0..AMPLITUDE_CHANNELS {
        let has_sound = (0..sample_count).any(|sample| {
            (0..2 * BAND_COUNT).any(|offset| {
                amplitude[amplitude_index(sample, channel, AMPLITUDE_REAL, 0) + offset] != 0.0
            })
        });
        if !has_sound {
            continue;
        }
        let bands: Vec<Vec<f32>> = (0..BAND_COUNT)
            .map(|band| band_pressure(amplitude, sample_count, sample_rate, channel, band))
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

/// Broadband pressure of one band, before band filtering: its real part minus
/// the Hilbert transform of its imaginary part.
fn band_pressure(
    amplitude: &[f32],
    sample_count: usize,
    sample_rate: u32,
    channel: usize,
    band: usize,
) -> Vec<f32> {
    let part = |part| -> Vec<f32> {
        (0..sample_count)
            .map(|sample| amplitude[amplitude_index(sample, channel, part, band)])
            .collect()
    };
    let mut pressure = part(AMPLITUDE_REAL);
    subtract_hilbert(&mut pressure, &part(AMPLITUDE_IMAGINARY), sample_rate, band);
    pressure
}

/// Subtracts the Hilbert transform of `imaginary` from `pressure`. The kernel
/// 2 / (pi n) for odd n maps cos to sin; it decays slowly, so it is cut at
/// eight periods of the band centre with a Hann taper. The band filter
/// applied afterwards hides the cut. Only nonzero samples cost anything, and
/// only arrivals with a phase have them.
fn subtract_hilbert(pressure: &mut [f32], imaginary: &[f32], sample_rate: u32, band: usize) {
    let half_length = (8.0 * sample_rate as f32 / BAND_CENTER_HZ[band]).round() as usize;
    for (center, &value) in imaginary.iter().enumerate() {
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

#[cfg(test)]
#[path = "../../tests/unit/acoustics/synthesis.rs"]
mod tests;
