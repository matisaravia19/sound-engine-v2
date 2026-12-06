//! Builders of [`Material`]s from the real values acoustic tables give.
//!
//! Tables give energy fractions without phase, averaged over every angle of
//! incidence, so they do not determine an admittance. These builders add the
//! simplest assumptions that do, and state them: a locally reacting surface
//! with a real admittance for absorption, and a limp mass for a panel.

use super::types::{
    BAND_CENTERS_HZ, BAND_COUNT, BandComplex, BandValues, Complex, Material, MaterialId,
};
use std::f64::consts::TAU;

/// Characteristic impedance of air `rho c` in kg/(m^2 s), at about 20 C.
pub const AIR_IMPEDANCE: f32 = 413.0;

/// Real admittance with the largest random-incidence absorption.
const PEAK_ADMITTANCE: f64 = 0.638_2;

/// Largest random-incidence absorption a real admittance gives, about 0.951.
pub fn peak_random_incidence_absorption() -> f32 {
    random_incidence_absorption(PEAK_ADMITTANCE) as f32
}

/// Absorption of a real normalized admittance `y` averaged over a diffuse
/// field (Paris' formula), in closed form:
/// `8 y (1 + y / (1 + y) - 2 y ln(1 + 1 / y))`.
fn random_incidence_absorption(y: f64) -> f64 {
    if y <= 0.0 {
        return 0.0;
    }
    8.0 * y * (1.0 + y / (1.0 + y) - 2.0 * y * (1.0 / y).ln_1p())
}

/// Real normalized admittance whose random-incidence absorption is
/// `absorption`, the value absorption tables give.
///
/// The average rises with the admittance up to about 0.951, at an admittance
/// of 0.638, and falls after it, so most values have two solutions: this
/// takes the smaller admittance (the stiffer surface). Values above the peak
/// get the peak. A real admittance reflects without a phase change at normal
/// incidence; the phase it gives at other angles, down to an inverted
/// reflection at grazing incidence, follows from that assumption. A
/// non-finite input gives a non-finite admittance, which scene validation
/// rejects.
pub fn admittance_from_absorption(absorption: f32) -> Complex {
    if !absorption.is_finite() {
        return Complex::real(f32::NAN);
    }
    let target = f64::from(absorption).max(0.0);
    if target >= random_incidence_absorption(PEAK_ADMITTANCE) {
        return Complex::real(PEAK_ADMITTANCE as f32);
    }
    // Monotonic on [0, PEAK_ADMITTANCE]; 64 halvings reach f64 resolution.
    let (mut low, mut high) = (0.0, PEAK_ADMITTANCE);
    for _ in 0..64 {
        let middle = 0.5 * (low + high);
        if random_incidence_absorption(middle) < target {
            low = middle;
        } else {
            high = middle;
        }
    }
    Complex::real((0.5 * (low + high)) as f32)
}

/// Odd normalized admittance of a limp panel of `surface_density` kg/m^2 at
/// `frequency_hz`: `2 rho c / (j omega m)`.
///
/// Opposite pressures `p` and `-p` on its faces push the panel with `2p`,
/// which moves its mass at `2p / (j omega m)`, and both faces with it. The
/// same pressure on both faces does not move it. The panel lags the pressure,
/// so its admittance is negative imaginary, and its transmission follows the
/// mass law at every angle.
pub fn limp_panel_admittance(surface_density: f32, frequency_hz: f32) -> Complex {
    let omega_mass = TAU * f64::from(frequency_hz) * f64::from(surface_density);
    Complex::new(0.0, (-2.0 * f64::from(AIR_IMPEDANCE) / omega_mass) as f32)
}

impl Material {
    /// A rigid, smooth surface: it reflects everything, unchanged.
    pub fn rigid(id: MaterialId) -> Self {
        Self::opaque(id, [Complex::ZERO; BAND_COUNT], [0.0; BAND_COUNT])
    }

    /// An opaque surface with one admittance per band for both faces.
    pub fn opaque(id: MaterialId, admittance: BandComplex, scattering: BandValues) -> Self {
        Self {
            id,
            even_admittance: admittance,
            odd_admittance: admittance,
            scattering,
        }
    }

    /// An opaque surface from tabulated random-incidence absorption and
    /// scattering coefficients per octave band, with the real admittance of
    /// [`admittance_from_absorption`].
    pub fn from_absorption(id: MaterialId, absorption: BandValues, scattering: BandValues) -> Self {
        Self::opaque(id, absorption.map(admittance_from_absorption), scattering)
    }

    /// A limp panel of `surface_density` kg/m^2 whose faces absorb as
    /// [`Material::from_absorption`] would, without what the panel lets
    /// through. The faces give way to every pressure, and the panel only to
    /// opposite ones, so the face admittance is the even one and the odd one
    /// adds the panel's motion ([`limp_panel_admittance`]). It must be a
    /// closed mesh, as every transmissive material.
    pub fn limp_panel(
        id: MaterialId,
        surface_density: f32,
        absorption: BandValues,
        scattering: BandValues,
    ) -> Self {
        let faces = absorption.map(admittance_from_absorption);
        let odd = std::array::from_fn(|band| {
            let panel = limp_panel_admittance(surface_density, BAND_CENTERS_HZ[band]);
            Complex::new(faces[band].re + panel.re, faces[band].im + panel.im)
        });
        Self {
            id,
            even_admittance: faces,
            odd_admittance: odd,
            scattering,
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/scene/materials.rs"]
mod tests;
