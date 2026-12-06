//! Builders of [`Material`]s from the energy fractions acoustic tables give.
//!
//! Tables give absorption, transmission and scattering per band, without
//! phase. The builders take them as they are, the same at every angle, and
//! add phases only where they are given or where a stated model sets them
//! ([`Material::mass_divider`]).

use super::types::{BAND_COUNT, BandValues, Complex, Material, MaterialId};

impl Material {
    /// A rigid, smooth surface: it reflects everything, unchanged.
    pub fn rigid(id: MaterialId) -> Self {
        Self::from_absorption(id, [0.0; BAND_COUNT], [0.0; BAND_COUNT])
    }

    /// An opaque surface from absorption and scattering coefficients per
    /// octave band, reflecting without a phase change. Absorption outside
    /// `[0, 1]` gives a material that scene validation rejects.
    pub fn from_absorption(id: MaterialId, absorption: BandValues, scattering: BandValues) -> Self {
        Self::new(
            id,
            absorption,
            scattering,
            [0.0; BAND_COUNT],
            [0.0; BAND_COUNT],
            [0.0; BAND_COUNT],
        )
    }

    /// A surface from energy fractions and phases per octave band:
    /// `absorption` (counting what passes through, as tables do),
    /// `scattering` of the reflected energy, `transmission` (at most
    /// `absorption`), and the phases in radians that the reflected and the
    /// transmitted pressure gain. Fractions that give more energy back than
    /// arrives give a material that scene validation rejects.
    pub fn new(
        id: MaterialId,
        absorption: BandValues,
        scattering: BandValues,
        transmission: BandValues,
        reflection_phase: BandValues,
        transmission_phase: BandValues,
    ) -> Self {
        Self {
            id,
            reflection: std::array::from_fn(|band| {
                Complex::from_polar((1.0 - absorption[band]).sqrt(), reflection_phase[band])
            }),
            transmission: std::array::from_fn(|band| {
                Complex::from_polar(transmission[band].sqrt(), transmission_phase[band])
            }),
            scattering,
        }
    }

    /// A divider that lets sound through by moving as a whole, like a limp
    /// mass, from its absorption, scattering and transmission per octave
    /// band.
    ///
    /// The phases are those of a limp panel at normal incidence. A panel that
    /// moves at `2p / (j omega m)` under the pressure difference reflects
    /// `1 / (1 - j b)` and lets through `-j b / (1 - j b)` for
    /// `b = 2 rho c / (omega m)`, so `transmission = b^2 / (1 + b^2)` sets
    /// `b`, and with it both phases: `atan b` for the reflection and
    /// `atan b - PI / 2` for the transmission, which lags almost a quarter
    /// period behind for any heavy wall. The magnitudes stay the given ones.
    pub fn mass_divider(
        id: MaterialId,
        absorption: BandValues,
        scattering: BandValues,
        transmission: BandValues,
    ) -> Self {
        let b = transmission.map(|tau| (tau / (1.0 - tau)).sqrt());
        let reflection_phase = b.map(f32::atan);
        let transmission_phase = reflection_phase.map(|phase| phase - std::f32::consts::FRAC_PI_2);
        Self::new(
            id,
            absorption,
            scattering,
            transmission,
            reflection_phase,
            transmission_phase,
        )
    }
}

#[cfg(test)]
#[path = "../../tests/unit/scene/materials.rs"]
mod tests;
