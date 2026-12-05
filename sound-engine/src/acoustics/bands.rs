//! Frequency bands a trace carries.
//!
//! Materials are authored in the eight octave bands of
//! [`crate::scene::BAND_CENTERS_HZ`]. A trace may carry fewer bands to make
//! every path lighter: the octaves are merged into groups of neighbours, as
//! evenly as the count allows. The shaders (`amplitude.glsl`) use the same
//! grouping, so both sides must be built from one `TracedBands`.

use crate::core::error::{SoundError, SoundResult};
use crate::scene::{BAND_CENTERS_HZ, BAND_COUNT as OCTAVE_COUNT};
use std::ops::Range;

/// Part of a deposited amplitude holding its real values.
pub(crate) const AMPLITUDE_REAL: usize = 0;

/// Part of a deposited amplitude holding its imaginary values.
pub(crate) const AMPLITUDE_IMAGINARY: usize = 1;

/// Output channels stored per sample; mono uses only the first.
pub(crate) const AMPLITUDE_CHANNELS: usize = 2;

/// Number of bands a trace carries, between one and the eight octaves.
///
/// Band `b` of `n` covers octaves `8b / n` up to `8(b + 1) / n` (integer
/// division), so eight bands are the octaves themselves and one band is
/// broadband.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TracedBands {
    count: usize,
}

impl TracedBands {
    /// One band per octave, the finest layout.
    #[cfg(test)]
    pub(crate) const OCTAVES: Self = Self {
        count: OCTAVE_COUNT,
    };

    /// Checks that `count` is between one and eight.
    pub(crate) fn new(count: u32) -> SoundResult<Self> {
        let count = count as usize;
        if !(1..=OCTAVE_COUNT).contains(&count) {
            return Err(SoundError::invalid_argument(format!(
                "band_count must be between 1 and {OCTAVE_COUNT}, got {count}"
            )));
        }
        Ok(Self {
            count,
        })
    }

    /// Number of bands.
    pub(crate) fn count(self) -> usize {
        self.count
    }

    /// Octaves band `band` covers, as indices into `BAND_CENTERS_HZ`.
    pub(crate) fn octaves(self, band: usize) -> Range<usize> {
        band * OCTAVE_COUNT / self.count..(band + 1) * OCTAVE_COUNT / self.count
    }

    /// Centre of a band in hertz: the geometric mean of the octave centres
    /// it covers. Octave centres double, so it lies half an octave above the
    /// first per further octave.
    pub(crate) fn center_hz(self, band: usize) -> f32 {
        let octaves = self.octaves(band);
        BAND_CENTERS_HZ[octaves.start] * 2_f32.powf(0.5 * (octaves.len() - 1) as f32)
    }

    /// Frequency in hertz between band `band - 1` and band `band`: the edge
    /// between the octaves on either side, half an octave below the first
    /// octave centre of `band`.
    pub(crate) fn crossover_hz(self, band: usize) -> f32 {
        BAND_CENTERS_HZ[self.octaves(band).start] * std::f32::consts::FRAC_1_SQRT_2
    }

    /// Floats per sample in the amplitude histogram: channels x parts x bands.
    pub(crate) fn values_per_sample(self) -> usize {
        AMPLITUDE_CHANNELS * 2 * self.count
    }

    /// Index of one band value in the histogram, matching `amplitudeIndex`
    /// in the shaders.
    pub(crate) fn amplitude_index(
        self,
        sample: usize,
        channel: usize,
        part: usize,
        band: usize,
    ) -> usize {
        ((sample * AMPLITUDE_CHANNELS + channel) * 2 + part) * self.count + band
    }
}

#[cfg(test)]
#[path = "../../tests/unit/acoustics/bands.rs"]
mod tests;
