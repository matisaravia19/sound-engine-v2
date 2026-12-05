//! Octave-band levels and error statistics shared by every case.
//!
//! Traced and exact responses are compared as octave-band levels: the mean
//! power of the transfer function over log-spaced frequencies inside each
//! band. Averaging over a band keeps fine interference ripples, which no
//! band-limited tracer reproduces exactly, from dominating the score.

use crate::reference::{Arrival, Complex, SPEED_OF_SOUND};
use sound_engine::scene::{BAND_CENTERS_HZ, BAND_COUNT};
use std::f64::consts::PI;

/// Frequencies sampled per octave band.
const FREQUENCIES_PER_BAND: usize = 24;

/// Octave-band levels in dB, one per band of `BAND_CENTERS_HZ`.
pub type Levels = [f64; BAND_COUNT];

/// The frequency grid of the eight octave bands.
pub struct Bands {
    frequencies: [Vec<f64>; BAND_COUNT],
}

impl Default for Bands {
    fn default() -> Self {
        Self::new()
    }
}

impl Bands {
    /// `FREQUENCIES_PER_BAND` log-spaced frequencies across each octave.
    pub fn new() -> Self {
        Self {
            frequencies: std::array::from_fn(|band| {
                let center = f64::from(BAND_CENTERS_HZ[band]);
                (0..FREQUENCIES_PER_BAND)
                    .map(|i| {
                        center * 2_f64.powf((i as f64 + 0.5) / FREQUENCIES_PER_BAND as f64 - 0.5)
                    })
                    .collect()
            }),
        }
    }

    /// Frequencies sampled in `band`.
    pub fn frequencies(&self, band: usize) -> &[f64] {
        &self.frequencies[band]
    }

    /// Upper edge in hertz of `band`.
    pub fn upper_edge(&self, band: usize) -> f64 {
        f64::from(BAND_CENTERS_HZ[band]) * std::f64::consts::SQRT_2
    }

    /// Levels of the transfer function `h(frequency, band)`.
    pub fn levels(&self, h: impl Fn(f64, usize) -> Complex) -> Levels {
        std::array::from_fn(|band| {
            let frequencies = &self.frequencies[band];
            let mean = frequencies.iter().map(|&f| h(f, band).power()).sum::<f64>()
                / frequencies.len() as f64;
            10.0 * mean.max(1.0e-30).log10()
        })
    }

    /// Levels of an exact response.
    pub fn exact(&self, arrivals: &[Arrival]) -> Levels {
        self.levels(|frequency, band| {
            let k = 2.0 * PI * frequency / SPEED_OF_SOUND;
            let mut h = Complex::ZERO;
            for arrival in arrivals {
                h +=
                    arrival.gain[band] * Complex::from_polar(arrival.pressure, -k * arrival.length);
            }
            h
        })
    }

    /// Levels of a traced impulse response sampled at `sample_rate`.
    pub fn traced(&self, ir: &[f32], sample_rate: u32) -> Levels {
        let nonzero: Vec<(f64, f64)> = ir
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0.0)
            .map(|(n, v)| (n as f64 / f64::from(sample_rate), f64::from(*v)))
            .collect();
        self.levels(|frequency, _| {
            let w = 2.0 * PI * frequency;
            let mut h = Complex::ZERO;
            for &(t, v) in &nonzero {
                h += Complex::from_polar(v, -w * t);
            }
            h
        })
    }
}

/// Empirical quantile `p` in `[0, 1]` (nearest rank); NaN when empty.
pub fn percentile(values: &mut [f64], p: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(f64::total_cmp);
    values[((values.len() - 1) as f64 * p).round() as usize]
}

/// `|measured - exact| / |exact|` in the L2 norm.
pub fn relative_l2(measured: &[f32], exact: &[f32]) -> f64 {
    let error: f64 = measured
        .iter()
        .zip(exact)
        .map(|(&m, &e)| (f64::from(m) - f64::from(e)).powi(2))
        .sum();
    let reference: f64 = exact.iter().map(|&e| f64::from(e).powi(2)).sum();
    (error / reference.max(1.0e-30)).sqrt()
}

#[cfg(test)]
#[path = "../tests/unit/analysis.rs"]
mod tests;
