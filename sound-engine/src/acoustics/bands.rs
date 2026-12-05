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
#[cfg(test)]
pub(crate) const AMPLITUDE_REAL: usize = 0;

/// Part of a deposited amplitude holding its imaginary values.
#[cfg(test)]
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
}

/// Layout of the band table the tracer fills and synthesis transforms.
///
/// Each ear and band owns one row of complex values in time order, so the
/// rows go straight into a batched FFT. A row is longer than the IR: the
/// band blending in synthesis spreads every arrival a little both ways in
/// time, and the zero tail gives that spread room before it wraps around.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BandRows {
    bands: TracedBands,
    /// Samples the tracer may write; later row entries stay zero.
    sample_count: usize,
    /// Power-of-two row length, the FFT length.
    row_length: usize,
}

impl BandRows {
    /// Lays out `bands` for an IR of `sample_count` samples. The padding is
    /// eight periods of the lowest octave: the slowest band shape fades
    /// within it, so what wraps around is negligible.
    pub(crate) fn new(bands: TracedBands, sample_count: usize, sample_rate: u32) -> Self {
        let padding = (8.0 * sample_rate as f32 / BAND_CENTERS_HZ[0]).ceil() as usize;
        Self {
            bands,
            sample_count,
            row_length: (sample_count + padding).next_power_of_two(),
        }
    }

    /// Bands the rows hold.
    pub(crate) fn bands(self) -> TracedBands {
        self.bands
    }

    /// Samples of the IR, the written prefix of every row.
    pub(crate) fn sample_count(self) -> usize {
        self.sample_count
    }

    /// Complex values per row, a power of two.
    pub(crate) fn row_length(self) -> usize {
        self.row_length
    }

    /// Rows in the table: one per ear and band.
    pub(crate) fn row_count(self) -> usize {
        AMPLITUDE_CHANNELS * self.bands.count
    }

    /// Floats in the whole table.
    pub(crate) fn value_count(self) -> usize {
        self.row_count() * self.row_length * 2
    }

    /// Index of one float, matching `amplitudeIndex` in the shaders.
    pub(crate) fn index(self, sample: usize, channel: usize, part: usize, band: usize) -> usize {
        ((channel * self.bands.count + band) * self.row_length + sample) * 2 + part
    }
}

/// Band amplitudes of one trace, before synthesis turns them into an IR.
///
/// For every IR sample, output channel and traced band it holds the complex
/// pressure that arrived in that sample, so single arrivals can be compared
/// with exact solutions band by band. It is a host copy, independent of the
/// pipeline that traced it.
#[derive(Debug, Clone, PartialEq)]
pub struct BandResponse {
    rows: BandRows,
    values: Vec<f32>,
}

impl BandResponse {
    /// Wraps values downloaded from a table laid out as `rows`.
    pub(crate) fn from_values(rows: BandRows, values: Vec<f32>) -> Self {
        assert_eq!(values.len(), rows.value_count());
        Self {
            rows,
            values,
        }
    }

    /// Bands the trace carried; band `b` of `n` covers octaves `8b / n` up
    /// to `8(b + 1) / n` of [`crate::scene::BAND_CENTERS_HZ`].
    pub fn band_count(&self) -> usize {
        self.rows.bands().count()
    }

    /// Samples of the response.
    pub fn sample_count(&self) -> usize {
        self.rows.sample_count()
    }

    /// Real and imaginary pressure that arrived in `sample` on `channel`
    /// (0 is left or mono, 1 right) in `band`.
    pub fn amplitude(&self, sample: usize, channel: usize, band: usize) -> (f32, f32) {
        assert!(
            sample < self.sample_count()
                && channel < AMPLITUDE_CHANNELS
                && band < self.band_count()
        );
        let index = self.rows.index(sample, channel, 0, band);
        (self.values[index], self.values[index + 1])
    }
}

#[cfg(test)]
impl BandResponse {
    /// An empty table.
    pub(crate) fn zeroed(rows: BandRows) -> Self {
        Self::from_values(rows, vec![0.0; rows.value_count()])
    }

    /// Layout of the table.
    pub(crate) fn rows(&self) -> BandRows {
        self.rows
    }

    /// All floats, laid out as [`BandRows::index`] describes.
    pub(crate) fn values(&self) -> &[f32] {
        &self.values
    }

    /// Adds `value` to one part of one band value.
    pub(crate) fn add(
        &mut self,
        sample: usize,
        channel: usize,
        part: usize,
        band: usize,
        value: f32,
    ) {
        assert!(sample < self.rows.sample_count);
        let index = self.rows.index(sample, channel, part, band);
        self.values[index] += value;
    }
}

#[cfg(test)]
#[path = "../../tests/unit/acoustics/bands.rs"]
mod tests;
