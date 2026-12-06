//! Ready-made room dividers (walls, doors, windows) from published
//! measurements.
//!
//! Each preset writes out its factors per octave band (63 Hz to 8 kHz): the
//! magnitude of its reflection, `sqrt(1 - absorption)`, where the absorption
//! counts what passes through, as tables do (where the quoted absorption is
//! below the transmitted share, it is raised to that share); the magnitude
//! of its transmission, `sqrt(tau)`, for the transmitted energy
//! `tau = 10^(-loss / 10)` of the quoted transmission loss; and the phase of
//! its reflection. The phases are those of a limp panel, a wall moved as a
//! whole by the pressure difference across it (the mass law), that lets
//! through the same `tau`: such a panel reflects `1 / (1 - j b)` and passes
//! `-j b / (1 - j b)` for `b = 2 rho c / (omega m)`, so its reflection leads
//! by `atan b = asin |T|` and its transmission lags a quarter period behind
//! the reflection. Light walls and low bands, which let more through, depart
//! most from a quarter period of lag.
//!
//! With the transmission a quarter period from the reflection,
//! `|R + T|^2 = |R - T|^2 = |R|^2 + |T|^2 <= 1`, so the divider is passive
//! whichever side the sound comes from. Magnitudes are rounded down to keep
//! that bound.
//!
//! Transmission loss: laboratory measurements in one-third octaves, turned
//! into octaves by averaging the transmitted energy of the thirds measured
//! inside each octave. Octaves with no measured third repeat their
//! neighbour; the 63 Hz and 8 kHz octaves often rest on one third only. Each
//! preset's thirds reproduce the STC rating its source prints.
//!
//! Absorption and scattering: the initial estimates of the BRAS database
//! (Aspöck et al., 2020, doi:10.14279/depositonce-6726.3, CC BY-SA 4.0) for
//! a matching surface, averaged over the thirds of each octave. BRAS took
//! them from material databases, and scattering from the depth of the
//! surface structure, not from measurements of these specimens.
//!
//! Like every transmissive material, a preset needs a closed mesh: a wall is
//! a box with some thickness.

use super::types::{BandValues, Complex, Material, MaterialId};
use std::f32::consts::FRAC_PI_2;

/// A divider with the magnitudes `reflection` and `transmission` per octave
/// band, its reflection at `phase` and its transmission a quarter period
/// behind.
fn divider(
    id: MaterialId,
    reflection: BandValues,
    transmission: BandValues,
    phase: BandValues,
    scattering: BandValues,
) -> Material {
    Material {
        id,
        reflection: std::array::from_fn(|band| Complex::from_polar(reflection[band], phase[band])),
        transmission: std::array::from_fn(|band| {
            Complex::from_polar(transmission[band], phase[band] - FRAC_PI_2)
        }),
        scattering,
    }
}

/// Scattering of the BRAS painted concrete and parquet surfaces.
const SMOOTH_SCATTERING: BandValues = [0.05, 0.05, 0.05, 0.05, 0.06, 0.09, 0.12, 0.17];
/// Scattering of the BRAS windows.
const GLASS_SCATTERING: BandValues = [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.08, 0.11];

impl Material {
    /// 190 mm hollow normal-weight concrete block wall, 238 kg/m^2, STC 49.
    ///
    /// Transmission: NRC RR-334 (Zeitler et al., 2015, doi:10.4224/21275887),
    /// Table A1.1, mean of BLK190(NW); the 8 kHz octave repeats the 4 kHz
    /// one. Surface: BRAS painted concrete (CR1).
    pub fn concrete_block_wall(id: MaterialId) -> Self {
        divider(
            id,
            // Absorption 0.035, 0.035, 0.036, 0.039, 0.041, 0.044, 0.046, 0.049;
            // loss 33.6, 35.6, 37.9, 44.4, 49.9, 56.8, 61.7, 61.7 dB.
            [
                0.9823, 0.9823, 0.9818, 0.9803, 0.9792, 0.9777, 0.9767, 0.9751,
            ],
            [
                0.0209, 0.0166, 0.0127, 0.00603, 0.0032, 0.00145, 0.000822, 0.000822,
            ],
            [
                0.0209, 0.0166, 0.0127, 0.0060, 0.0032, 0.0015, 0.0008, 0.0008,
            ],
            SMOOTH_SCATTERING,
        )
    }

    /// Drywall partition: one layer of 16 mm gypsum board on each side of
    /// 65 mm steel studs, empty cavity, STC 35.
    ///
    /// Transmission: NRC IRC-IR-761 (Halliwell et al., 1998,
    /// doi:10.4224/20331556), specimen G16_SS65(406)_G16, test TL-93-057.
    /// Surface: BRAS plaster (CR2).
    pub fn drywall_wall(id: MaterialId) -> Self {
        divider(
            id,
            // Absorption 0.039, 0.021 (raised to 0.050), 0.046, 0.052, 0.052, 0.056,
            // 0.058, 0.078; loss 17.8, 13.0, 26.7, 43.3, 53.8, 39.5, 45.2, 53.3 dB.
            [
                0.9803, 0.9746, 0.9767, 0.9736, 0.9736, 0.9715, 0.9705, 0.9602,
            ],
            [
                0.129, 0.2238, 0.0462, 0.00684, 0.00204, 0.0106, 0.0055, 0.00216,
            ],
            [
                0.1294, 0.2257, 0.0462, 0.0068, 0.0020, 0.0106, 0.0055, 0.0022,
            ],
            [0.05, 0.05, 0.05, 0.05, 0.07, 0.09, 0.13, 0.19],
        )
    }

    /// Solid-core flush wood door, 0.9 x 2.1 m, closed against its weather
    /// strip, STC 27.
    ///
    /// Transmission: NBS Building Science Series 77 (Sabine et al., 1975),
    /// Table C-6, test W-90-71. Surface: BRAS parquet (CR4).
    pub fn solid_wood_door(id: MaterialId) -> Self {
        divider(
            id,
            // Absorption 0.064, 0.047, 0.039, 0.037, 0.058, 0.139, 0.178, 0.173;
            // loss 20.0, 22.8, 27.0, 28.8, 26.2, 25.6, 29.2, 35.0 dB.
            [
                0.9674, 0.9762, 0.9803, 0.9813, 0.9705, 0.9279, 0.9066, 0.9093,
            ],
            [0.1, 0.0724, 0.0447, 0.0363, 0.049, 0.0525, 0.0347, 0.0178],
            [
                0.1002, 0.0725, 0.0447, 0.0363, 0.0490, 0.0525, 0.0347, 0.0178,
            ],
            SMOOTH_SCATTERING,
        )
    }

    /// Hollow-core flush wood door, 0.9 x 2.1 m, closed against its weather
    /// strip, STC 20.
    ///
    /// Transmission: NBS Building Science Series 77 (Sabine et al., 1975),
    /// Table C-6, test W-92-71. Surface: BRAS parquet (CR4).
    pub fn hollow_wood_door(id: MaterialId) -> Self {
        divider(
            id,
            // Absorption 0.064, 0.047 (raised to 0.052), 0.039, 0.037, 0.058, 0.139,
            // 0.178, 0.173; loss 13.0, 12.8, 14.6, 17.0, 17.5, 22.6, 28.2, 30.0 dB.
            [
                0.9674, 0.9734, 0.9803, 0.9813, 0.9705, 0.9279, 0.9066, 0.9093,
            ],
            [0.224, 0.229, 0.186, 0.141, 0.133, 0.0741, 0.0389, 0.0316],
            [
                0.2259, 0.2311, 0.1871, 0.1415, 0.1334, 0.0742, 0.0389, 0.0316,
            ],
            SMOOTH_SCATTERING,
        )
    }

    /// Single-glazed window: 1.8 x 1.5 m picture window, one pane of
    /// double-strength glass (about 3 mm), STC 29.
    ///
    /// Transmission: NBS Building Science Series 77 (Sabine et al., 1975),
    /// Table C-6, test W-7-71. Surface: BRAS windows (CR2).
    pub fn single_glazed_window(id: MaterialId) -> Self {
        divider(
            id,
            // Absorption 0.126, 0.102, 0.082, 0.059, 0.071, 0.123, 0.093, 0.116;
            // loss 24.0, 22.2, 22.5, 25.8, 28.8, 33.2, 26.5, 31.0 dB.
            [
                0.9348, 0.9476, 0.9581, 0.9700, 0.9638, 0.9364, 0.9523, 0.9402,
            ],
            [
                0.0631, 0.0776, 0.075, 0.0513, 0.0363, 0.0219, 0.0473, 0.0282,
            ],
            [
                0.0631, 0.0777, 0.0751, 0.0513, 0.0363, 0.0219, 0.0473, 0.0282,
            ],
            GLASS_SCATTERING,
        )
    }

    /// Double-glazed window: the same picture window with 25 mm insulating
    /// glass, STC 34.
    ///
    /// Transmission: NBS Building Science Series 77 (Sabine et al., 1975),
    /// Table C-6, test W-10-71. Surface: BRAS windows (CR2).
    pub fn double_glazed_window(id: MaterialId) -> Self {
        divider(
            id,
            // Absorption 0.126, 0.102, 0.082, 0.059, 0.071, 0.123, 0.093, 0.116;
            // loss 28.0, 25.0, 22.6, 30.8, 36.6, 35.2, 38.3, 46.0 dB.
            [
                0.9348, 0.9476, 0.9581, 0.9700, 0.9638, 0.9364, 0.9523, 0.9402,
            ],
            [
                0.0398, 0.0562, 0.0741, 0.0288, 0.0148, 0.0174, 0.0122, 0.00501,
            ],
            [
                0.0398, 0.0562, 0.0742, 0.0288, 0.0148, 0.0174, 0.0122, 0.0050,
            ],
            GLASS_SCATTERING,
        )
    }
}

#[cfg(test)]
#[path = "../../tests/unit/scene/presets.rs"]
mod tests;
