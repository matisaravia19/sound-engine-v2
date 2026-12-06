//! Ready-made room dividers (walls, doors, windows) from published
//! measurements.
//!
//! Each preset takes the measured data quoted with it as they are: absorption
//! (counting what passes through, as tables do; where it is below the
//! transmitted share, it is raised to that share), transmission loss and
//! scattering, the same at every angle. The phases are those of a wall that
//! moves as a mass (see `divider`).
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

/// A divider from its absorption and transmission loss in dB per octave band
/// (63 Hz to 8 kHz), with the phases of a limp panel at normal incidence.
///
/// A panel moved as a whole by the pressure difference across it reflects
/// `1 / (1 - j b)` and lets through `-j b / (1 - j b)`, for
/// `b = 2 rho c / (omega m)`. Its transmitted energy, `b^2 / (1 + b^2)`, sets
/// `b`, and with it both phases: `atan b` for the reflection and
/// `atan b - PI / 2` for the transmission, which lags almost a quarter period
/// behind for any heavy wall. The magnitudes stay the measured ones.
fn divider(
    id: MaterialId,
    absorption: BandValues,
    loss_db: BandValues,
    scattering: BandValues,
) -> Material {
    let transmission = loss_db.map(|loss| 10.0_f32.powf(-loss / 10.0));
    Material {
        id,
        reflection: std::array::from_fn(|band| {
            let absorption = absorption[band].max(transmission[band]);
            let phase = (transmission[band] / (1.0 - transmission[band]))
                .sqrt()
                .atan();
            Complex::from_polar((1.0 - absorption).sqrt(), phase)
        }),
        transmission: transmission.map(|tau| {
            let phase = (tau / (1.0 - tau)).sqrt().atan() - FRAC_PI_2;
            Complex::from_polar(tau.sqrt(), phase)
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
            [0.035, 0.035, 0.036, 0.039, 0.041, 0.044, 0.046, 0.049],
            [33.6, 35.6, 37.9, 44.4, 49.9, 56.8, 61.7, 61.7],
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
            [0.039, 0.021, 0.046, 0.052, 0.052, 0.056, 0.058, 0.078],
            [17.8, 13.0, 26.7, 43.3, 53.8, 39.5, 45.2, 53.3],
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
            [0.064, 0.047, 0.039, 0.037, 0.058, 0.139, 0.178, 0.173],
            [20.0, 22.8, 27.0, 28.8, 26.2, 25.6, 29.2, 35.0],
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
            [0.064, 0.047, 0.039, 0.037, 0.058, 0.139, 0.178, 0.173],
            [13.0, 12.8, 14.6, 17.0, 17.5, 22.6, 28.2, 30.0],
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
            [0.126, 0.102, 0.082, 0.059, 0.071, 0.123, 0.093, 0.116],
            [24.0, 22.2, 22.5, 25.8, 28.8, 33.2, 26.5, 31.0],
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
            [0.126, 0.102, 0.082, 0.059, 0.071, 0.123, 0.093, 0.116],
            [28.0, 25.0, 22.6, 30.8, 36.6, 35.2, 38.3, 46.0],
            GLASS_SCATTERING,
        )
    }
}

#[cfg(test)]
#[path = "../../tests/unit/scene/presets.rs"]
mod tests;
