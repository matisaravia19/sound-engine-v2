//! Turns the traced amplitude histogram into a time-domain pressure IR.
//!
//! Every arrival adds its complex pressure per traced band into the sample of
//! its delay, so the histogram already is the IR, one complex signal per band.
//! Synthesis only turns each band into a real signal and sums the bands:
//! - A band value a = A e^(j phi) is a pulse x shifted by phi, which is
//!   x cos(phi) - H{x} sin(phi), with H the Hilbert transform. So a band's
//!   signal is its real part minus the Hilbert transform of its imaginary part.
//! - Bands are split by zero-phase complementary filters whose sum is exactly
//!   the identity, so an arrival with equal amplitude in every band stays a
//!   single impulse.

use super::IrSample;
use super::bands::{AMPLITUDE_CHANNELS, AMPLITUDE_IMAGINARY, AMPLITUDE_REAL, TracedBands};

/// Synthesizes `sample_count` stereo pressure samples from a histogram of
/// `bands`, laid out as [`TracedBands::amplitude_index`] describes.
pub(crate) fn synthesize(
    amplitude: &[f32],
    sample_count: usize,
    sample_rate: u32,
    bands: TracedBands,
) -> Vec<IrSample> {
    assert!(amplitude.len() >= sample_count * bands.values_per_sample());
    let mut samples = vec![IrSample::zero(); sample_count];
    for channel in 0..AMPLITUDE_CHANNELS {
        let has_sound = (0..sample_count).any(|sample| {
            (0..2 * bands.count()).any(|offset| {
                amplitude[bands.amplitude_index(sample, channel, AMPLITUDE_REAL, 0) + offset] != 0.0
            })
        });
        if !has_sound {
            continue;
        }
        let signals: Vec<Vec<f32>> = (0..bands.count())
            .map(|band| band_pressure(amplitude, sample_count, sample_rate, channel, bands, band))
            .collect();
        let pressure = combine_bands(&signals, bands, sample_rate);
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
    bands: TracedBands,
    band: usize,
) -> Vec<f32> {
    let part = |part| -> Vec<f32> {
        (0..sample_count)
            .map(|sample| amplitude[bands.amplitude_index(sample, channel, part, band)])
            .collect()
    };
    let mut pressure = part(AMPLITUDE_REAL);
    subtract_hilbert(
        &mut pressure,
        &part(AMPLITUDE_IMAGINARY),
        sample_rate,
        bands.center_hz(band),
    );
    pressure
}

/// Subtracts the Hilbert transform of `imaginary` from `pressure`. The kernel
/// 2 / (pi n) for odd n maps cos to sin; it decays slowly, so it is cut at
/// eight periods of the band centre with a Hann taper. The band filter
/// applied afterwards hides the cut. Only nonzero samples cost anything, and
/// only arrivals with a phase have them.
fn subtract_hilbert(pressure: &mut [f32], imaginary: &[f32], sample_rate: u32, center_hz: f32) {
    let half_length = (8.0 * sample_rate as f32 / center_hz).round() as usize;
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
/// With L_k the lowpass at the crossover between bands k-1 and k (the
/// octave edge between them), band 0 is filtered by L_1, band b by
/// L_{b+1} - L_b and the top band by 1 - L_{n-1}. Regrouping the sum by
/// filter, sum_b H_b s_b = s_{n-1} + sum_k L_k (s_{k-1} - s_k), which needs
/// one lowpass per crossover and is exactly s for equal bands.
fn combine_bands(signals: &[Vec<f32>], bands: TracedBands, sample_rate: u32) -> Vec<f32> {
    let mut output = signals[bands.count() - 1].clone();
    for crossover in 1..bands.count() {
        let cutoff = bands.crossover_hz(crossover);
        let mut difference: Vec<f32> = signals[crossover - 1]
            .iter()
            .zip(&signals[crossover])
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
