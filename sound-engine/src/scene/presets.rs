//! Ready-made room dividers (walls, doors, windows) from published
//! measurements.
//!
//! Each preset has hard-wearing faces with a small real admittance `y` and a
//! wall that moves as a mass, adding `-j b` to the odd admittance (see
//! [`Material`]). The values were fitted once, offline, so that the averages
//! over a diffuse field reproduce the measured data quoted with each preset,
//! to 0.05 dB of transmission loss and 0.001 of absorption. Absorption counts
//! what passes through, as in tables; where the measured absorption is below
//! the transmitted share, the faces are lossless (`y = 0`).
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

/// A divider with real face admittance `faces` and mass-like wall motion
/// `motion` per band: even `y`, odd `y - j b`.
fn divider(
    id: MaterialId,
    faces: BandValues,
    motion: BandValues,
    scattering: BandValues,
) -> Material {
    Material {
        id,
        even_admittance: faces.map(Complex::real),
        odd_admittance: std::array::from_fn(|band| Complex::new(faces[band], -motion[band])),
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
    ///
    /// Octaves 63 Hz to 8 kHz. Loss, dB: 33.6, 35.6, 37.9, 44.4, 49.9, 56.8,
    /// 61.7, 61.7. Absorption: 0.035, 0.035, 0.036, 0.039, 0.041, 0.044,
    /// 0.046, 0.049.
    pub fn concrete_block_wall(id: MaterialId) -> Self {
        divider(
            id,
            [
                4.530e-3, 4.549e-3, 4.698e-3, 5.122e-3, 5.400e-3, 5.815e-3, 6.092e-3, 6.510e-3,
            ],
            [
                7.934e-3, 6.273e-3, 4.814e-3, 2.293e-3, 1.226e-3, 5.595e-4, 3.205e-4, 3.237e-4,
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
    ///
    /// Octaves 63 Hz to 8 kHz. Loss, dB: 17.8, 13.0, 26.7, 43.3, 53.8, 39.5,
    /// 45.2, 53.3. Absorption: 0.039, 0.021, 0.046, 0.052, 0.052, 0.056,
    /// 0.058, 0.078.
    pub fn drywall_wall(id: MaterialId) -> Self {
        divider(
            id,
            [
                2.996e-3, 0.0, 5.837e-3, 6.925e-3, 6.930e-3, 7.482e-3, 7.775e-3, 1.067e-2,
            ],
            [
                5.566e-2, 1.054e-1, 1.868e-2, 2.721e-3, 8.115e-4, 4.271e-3, 2.225e-3, 9.225e-4,
            ],
            [0.05, 0.05, 0.05, 0.05, 0.07, 0.09, 0.13, 0.19],
        )
    }

    /// Solid-core flush wood door, 0.9 x 2.1 m, closed against its weather
    /// strip, STC 27.
    ///
    /// Transmission: NBS Building Science Series 77 (Sabine et al., 1975),
    /// Table C-6, test W-90-71. Surface: BRAS parquet (CR4).
    ///
    /// Octaves 63 Hz to 8 kHz. Loss, dB: 20.0, 22.8, 27.0, 28.8, 26.2, 25.6,
    /// 29.2, 35.0. Absorption: 0.064, 0.047, 0.039, 0.037, 0.058, 0.139,
    /// 0.178, 0.173.
    pub fn solid_wood_door(id: MaterialId) -> Self {
        divider(
            id,
            [
                7.376e-3, 5.585e-3, 4.888e-3, 4.697e-3, 7.492e-3, 1.984e-2, 2.664e-2, 2.587e-2,
            ],
            [
                4.418e-2, 3.015e-2, 1.768e-2, 1.414e-2, 2.044e-2, 2.564e-2, 1.791e-2, 9.085e-3,
            ],
            SMOOTH_SCATTERING,
        )
    }

    /// Hollow-core flush wood door, 0.9 x 2.1 m, closed against its weather
    /// strip, STC 20.
    ///
    /// Transmission: NBS Building Science Series 77 (Sabine et al., 1975),
    /// Table C-6, test W-92-71. Surface: BRAS parquet (CR4).
    ///
    /// Octaves 63 Hz to 8 kHz. Loss, dB: 13.0, 12.8, 14.6, 17.0, 17.5, 22.6,
    /// 28.2, 30.0. Absorption: 0.064, 0.047, 0.039, 0.037, 0.058, 0.139,
    /// 0.178, 0.173.
    pub fn hollow_wood_door(id: MaterialId) -> Self {
        divider(
            id,
            [
                1.913e-3, 0.0, 5.801e-4, 2.277e-3, 5.485e-3, 1.949e-2, 2.660e-2, 2.579e-2,
            ],
            [
                1.076e-1, 1.086e-1, 8.413e-2, 6.146e-2, 5.986e-2, 3.657e-2, 2.012e-2, 1.620e-2,
            ],
            SMOOTH_SCATTERING,
        )
    }

    /// Single-glazed window: 1.8 x 1.5 m picture window, one pane of
    /// double-strength glass (about 3 mm), STC 29.
    ///
    /// Transmission: NBS Building Science Series 77 (Sabine et al., 1975),
    /// Table C-6, test W-7-71. Surface: BRAS windows (CR2).
    ///
    /// Octaves 63 Hz to 8 kHz. Loss, dB: 24.0, 22.2, 22.5, 25.8, 28.8, 33.2,
    /// 26.5, 31.0. Absorption: 0.126, 0.102, 0.082, 0.059, 0.071, 0.123,
    /// 0.093, 0.116.
    pub fn single_glazed_window(id: MaterialId) -> Self {
        divider(
            id,
            [
                1.757e-2, 1.355e-2, 1.057e-2, 7.606e-3, 9.494e-3, 1.752e-2, 1.265e-2, 1.638e-2,
            ],
            [
                3.032e-2, 3.611e-2, 3.360e-2, 2.149e-2, 1.546e-2, 1.028e-2, 2.125e-2, 1.310e-2,
            ],
            GLASS_SCATTERING,
        )
    }

    /// Double-glazed window: the same picture window with 25 mm insulating
    /// glass, STC 34.
    ///
    /// Transmission: NBS Building Science Series 77 (Sabine et al., 1975),
    /// Table C-6, test W-10-71. Surface: BRAS windows (CR2).
    ///
    /// Octaves 63 Hz to 8 kHz. Loss, dB: 28.0, 25.0, 22.6, 30.8, 36.6, 35.2,
    /// 38.3, 46.0. Absorption: 0.126, 0.102, 0.082, 0.059, 0.071, 0.123,
    /// 0.093, 0.116.
    pub fn double_glazed_window(id: MaterialId) -> Self {
        divider(
            id,
            [
                1.787e-2, 1.391e-2, 1.059e-2, 7.825e-3, 9.624e-3, 1.755e-2, 1.290e-2, 1.647e-2,
            ],
            [
                1.893e-2, 2.582e-2, 3.319e-2, 1.186e-2, 6.219e-3, 8.160e-3, 5.375e-3, 2.318e-3,
            ],
            GLASS_SCATTERING,
        )
    }
}
