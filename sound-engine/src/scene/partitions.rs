//! Room dividers (walls, floors, ceilings, doors, windows) from the two
//! values a designer or a data sheet gives per band: how much sound the
//! divider takes from the room and how much it lets through.
//!
//! The divider is modelled as [`Material::limp_panel`] is, with faces that
//! absorb through a real admittance and a panel that moves as a mass, but
//! the face admittance and the panel's mass are fitted per band, so that the
//! averages over a diffuse field match the requested values.

use super::materials::admittance_from_absorption;
use super::types::{BAND_COUNT, BandValues, Complex, Material, MaterialId};
use std::f64::consts::PI;

/// Acoustic data of a room divider, per octave band of
/// [`BAND_CENTERS_HZ`](super::BAND_CENTERS_HZ), all averaged over a diffuse
/// field as tables give them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Partition {
    /// Random-incidence absorption coefficient: the share of the incident
    /// energy that does not come back, which counts what passes through, as
    /// in absorption tables. Values below the transmitted share are raised to
    /// it.
    pub absorption: BandValues,
    /// Sound reduction index in dB: `10 log10(1 / tau)` for the transmitted
    /// share `tau`, as transmission-loss tables give it.
    pub transmission_loss_db: BandValues,
    /// Fraction of the reflected energy scattered diffusely.
    pub scattering: BandValues,
}

// Presets from published measurements.
//
// Transmission loss: laboratory measurements in one-third octaves, turned
// into octaves by averaging the transmitted energy of the thirds measured
// inside each octave. Octaves with no measured third repeat their neighbour;
// the 63 Hz and 8 kHz octaves often rest on one third only. Each preset's
// thirds reproduce the STC rating the source prints.
//
// Absorption and scattering: the initial estimates of the BRAS database
// (Aspöck et al., 2020, doi:10.14279/depositonce-6726.3, CC BY-SA 4.0) for a
// matching surface, averaged over the thirds of each octave. BRAS took them
// from material databases, and scattering from the depth of the surface
// structure, not from measurements of these specimens.
impl Partition {
    /// 190 mm hollow normal-weight concrete block wall, 238 kg/m^2, STC 49.
    ///
    /// Transmission: NRC RR-334 (Zeitler et al., 2015,
    /// doi:10.4224/21275887), Table A1.1, mean of BLK190(NW); the 8 kHz
    /// octave repeats the 4 kHz one. Surface: BRAS painted concrete (CR1).
    pub const CONCRETE_BLOCK_WALL: Self = Self {
        absorption: [0.035, 0.035, 0.036, 0.039, 0.041, 0.044, 0.046, 0.049],
        transmission_loss_db: [33.6, 35.6, 37.9, 44.4, 49.9, 56.8, 61.7, 61.7],
        scattering: [0.05, 0.05, 0.05, 0.05, 0.06, 0.09, 0.12, 0.17],
    };

    /// Drywall partition: one layer of 16 mm gypsum board on each side of
    /// 65 mm steel studs, empty cavity, STC 35.
    ///
    /// Transmission: NRC IRC-IR-761 (Halliwell et al., 1998,
    /// doi:10.4224/20331556), specimen G16_SS65(406)_G16, test TL-93-057.
    /// Surface: BRAS plaster (CR2); the board's own low-frequency absorption
    /// comes through what it lets through.
    pub const DRYWALL_WALL: Self = Self {
        absorption: [0.039, 0.021, 0.046, 0.052, 0.052, 0.056, 0.058, 0.078],
        transmission_loss_db: [17.8, 13.0, 26.7, 43.3, 53.8, 39.5, 45.2, 53.3],
        scattering: [0.05, 0.05, 0.05, 0.05, 0.07, 0.09, 0.13, 0.19],
    };

    /// Solid-core flush wood door, 0.9 x 2.1 m, closed against its weather
    /// strip, STC 27.
    ///
    /// Transmission: NBS Building Science Series 77 (Sabine et al., 1975),
    /// Table C-6, test W-90-71. Surface: BRAS parquet (CR4).
    pub const SOLID_WOOD_DOOR: Self = Self {
        absorption: [0.064, 0.047, 0.039, 0.037, 0.058, 0.139, 0.178, 0.173],
        transmission_loss_db: [20.0, 22.8, 27.0, 28.8, 26.2, 25.6, 29.2, 35.0],
        scattering: [0.05, 0.05, 0.05, 0.05, 0.06, 0.09, 0.12, 0.17],
    };

    /// Hollow-core flush wood door, 0.9 x 2.1 m, closed against its weather
    /// strip, STC 20.
    ///
    /// Transmission: NBS Building Science Series 77 (Sabine et al., 1975),
    /// Table C-6, test W-92-71. Surface: BRAS parquet (CR4).
    pub const HOLLOW_WOOD_DOOR: Self = Self {
        absorption: [0.064, 0.047, 0.039, 0.037, 0.058, 0.139, 0.178, 0.173],
        transmission_loss_db: [13.0, 12.8, 14.6, 17.0, 17.5, 22.6, 28.2, 30.0],
        scattering: [0.05, 0.05, 0.05, 0.05, 0.06, 0.09, 0.12, 0.17],
    };

    /// Single-glazed window: 1.8 x 1.5 m picture window, one pane of
    /// double-strength glass (about 3 mm), STC 29.
    ///
    /// Transmission: NBS Building Science Series 77 (Sabine et al., 1975),
    /// Table C-6, test W-7-71. Surface: BRAS windows (CR2).
    pub const SINGLE_GLAZED_WINDOW: Self = Self {
        absorption: [0.126, 0.102, 0.082, 0.059, 0.071, 0.123, 0.093, 0.116],
        transmission_loss_db: [24.0, 22.2, 22.5, 25.8, 28.8, 33.2, 26.5, 31.0],
        scattering: [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.08, 0.11],
    };

    /// Double-glazed window: the same picture window with 25 mm insulating
    /// glass, STC 34.
    ///
    /// Transmission: NBS Building Science Series 77 (Sabine et al., 1975),
    /// Table C-6, test W-10-71. Surface: BRAS windows (CR2).
    pub const DOUBLE_GLAZED_WINDOW: Self = Self {
        absorption: [0.126, 0.102, 0.082, 0.059, 0.071, 0.123, 0.093, 0.116],
        transmission_loss_db: [28.0, 25.0, 22.6, 30.8, 36.6, 35.2, 38.3, 46.0],
        scattering: [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.08, 0.11],
    };

    /// Every preset with its name, for listings and tests.
    pub const PRESETS: [(&'static str, Self); 6] = [
        ("concrete block wall", Self::CONCRETE_BLOCK_WALL),
        ("drywall wall", Self::DRYWALL_WALL),
        ("solid wood door", Self::SOLID_WOOD_DOOR),
        ("hollow wood door", Self::HOLLOW_WOOD_DOOR),
        ("single-glazed window", Self::SINGLE_GLAZED_WINDOW),
        ("double-glazed window", Self::DOUBLE_GLAZED_WINDOW),
    ];
}

impl Material {
    /// A room divider from its absorption and transmission loss per band.
    ///
    /// Each band gets a real face admittance `y`, for both faces, and a panel
    /// moving as a mass, which adds `-j b` to the odd admittance. `b` sets
    /// the transmission; given it, `y` sets the absorption, which grows with
    /// it from the transmitted share up to a peak. Absorption above the peak
    /// gets the peak, about 0.95 for small transmission. The angles follow
    /// from the mass assumption, so a divider transmits most at normal
    /// incidence, as the mass law does; coincidence and resonances only enter
    /// through the band averages. Like every transmissive material, its mesh
    /// must be closed, so a wall is a box with some thickness.
    pub fn partition(id: MaterialId, partition: &Partition) -> Self {
        let quadrature = DiffuseQuadrature::new();
        let mut even = [Complex::ZERO; BAND_COUNT];
        let mut odd = [Complex::ZERO; BAND_COUNT];
        for band in 0..BAND_COUNT {
            let (y, b) = quadrature.fit(
                partition.absorption[band],
                partition.transmission_loss_db[band],
            );
            even[band] = Complex::real(y as f32);
            odd[band] = Complex::new(y as f32, (-b) as f32);
        }
        Self {
            id,
            even_admittance: even,
            odd_admittance: odd,
            scattering: partition.scattering,
        }
    }
}

/// Number of quadrature nodes for the diffuse-field averages.
const NODES: usize = 32;

/// Largest face admittance searched for the absorption peak, above the
/// opaque peak at 0.638 that transmission only lowers.
const MAX_FACE_ADMITTANCE: f64 = 2.0;

/// Range of the panel term `b`, searched on a logarithmic scale. The lower
/// end transmits less than -200 dB, the upper end lets almost everything
/// through.
const PANEL_RANGE: (f64, f64) = (1.0e-12, 1.0e6);

/// Halvings for every bisection and golden-section search, well past `f32`
/// resolution.
const ITERATIONS: usize = 60;

/// Gauss-Legendre rule for the diffuse-field average `2 ∫ f(u) u du` over
/// the cosine `u` of the incidence angle (Paris' formula).
///
/// The rule runs over `t` with `u = t^2`: a heavy panel transmits only close
/// to grazing incidence, at small `u`, and the substitution puts more nodes
/// there. With it, 32 nodes reproduce the transmission loss of a limp panel
/// to 0.01 dB up to 65 dB.
struct DiffuseQuadrature {
    /// Cosines of incidence at the nodes.
    cosines: [f64; NODES],
    /// Weights including `2 u du = 4 t^3 dt`; they sum to one.
    weights: [f64; NODES],
}

impl DiffuseQuadrature {
    fn new() -> Self {
        let mut cosines = [0.0; NODES];
        let mut weights = [0.0; NODES];
        for (i, (node, weight)) in gauss_legendre().into_iter().enumerate() {
            // From [-1, 1] to t in [0, 1].
            let t = 0.5 * (node + 1.0);
            cosines[i] = t * t;
            weights[i] = 0.5 * weight * 4.0 * t * t * t;
        }
        Self {
            cosines,
            weights,
        }
    }

    /// Diffuse-field absorption `1 - |R|^2` and transmission `|T|^2` with
    /// even admittance `y` and odd admittance `y - j b`.
    fn energies(&self, y: f64, b: f64) -> (f64, f64) {
        let (mut absorption, mut transmission) = (0.0, 0.0);
        for (&u, &weight) in self.cosines.iter().zip(&self.weights) {
            let even = (u - y) / (u + y);
            // (u - y + j b) / (u + y - j b), multiplied out.
            let denominator = (u + y) * (u + y) + b * b;
            let odd_re = (u * u - y * y - b * b) / denominator;
            let odd_im = 2.0 * u * b / denominator;
            let reflected = 0.25 * ((even + odd_re).powi(2) + odd_im * odd_im);
            let transmitted = 0.25 * ((even - odd_re).powi(2) + odd_im * odd_im);
            absorption += weight * (1.0 - reflected);
            transmission += weight * transmitted;
        }
        (absorption, transmission)
    }

    /// Panel term that transmits `tau` with face admittance `y`. The
    /// transmission rises with `b`, from zero (an opaque surface) up to what
    /// a massless panel lets through.
    fn panel(&self, y: f64, tau: f64) -> f64 {
        let (mut low, mut high) = (PANEL_RANGE.0.ln(), PANEL_RANGE.1.ln());
        for _ in 0..ITERATIONS {
            let middle = 0.5 * (low + high);
            if self.energies(y, middle.exp()).1 < tau {
                low = middle;
            } else {
                high = middle;
            }
        }
        (0.5 * (low + high)).exp()
    }

    /// Absorption with face admittance `y` once the panel transmits `tau`.
    fn absorption(&self, y: f64, tau: f64) -> f64 {
        self.energies(y, self.panel(y, tau)).0
    }

    /// Face admittance and panel term for the requested absorption and
    /// transmission loss. Non-finite inputs give non-finite admittances,
    /// which scene validation rejects.
    fn fit(&self, absorption: f32, transmission_loss_db: f32) -> (f64, f64) {
        if !absorption.is_finite() || !transmission_loss_db.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        let tau = 10f64.powf(-f64::from(transmission_loss_db.max(0.0)) / 10.0);
        if tau <= 0.0 {
            return (f64::from(admittance_from_absorption(absorption).re), 0.0);
        }
        let target = f64::from(absorption).max(tau);

        // Even a massless panel cannot transmit `tau` through faces stiffer
        // than this; find where that limit falls.
        let mut top = MAX_FACE_ADMITTANCE;
        if self.energies(top, PANEL_RANGE.1).1 < tau {
            let (mut low, mut high) = (0.0, top);
            for _ in 0..ITERATIONS {
                let middle = 0.5 * (low + high);
                if self.energies(middle, PANEL_RANGE.1).1 < tau {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            top = low;
        }

        // The absorption rises from `tau` at y = 0 to a single peak, then
        // falls: locate the peak by golden section.
        let ratio = 0.5 * (5f64.sqrt() - 1.0);
        let (mut low, mut high) = (0.0, top);
        for _ in 0..ITERATIONS {
            let left = high - ratio * (high - low);
            let right = low + ratio * (high - low);
            if self.absorption(left, tau) < self.absorption(right, tau) {
                low = left;
            } else {
                high = right;
            }
        }
        let peak = 0.5 * (low + high);
        if target >= self.absorption(peak, tau) {
            return (peak, self.panel(peak, tau));
        }

        // Below the peak, take the stiffer face, as admittance_from_absorption
        // does.
        let (mut low, mut high) = (0.0, peak);
        for _ in 0..ITERATIONS {
            let middle = 0.5 * (low + high);
            if self.absorption(middle, tau) < target {
                low = middle;
            } else {
                high = middle;
            }
        }
        let y = 0.5 * (low + high);
        (y, self.panel(y, tau))
    }
}

/// Nodes on `[-1, 1]` and weights of the Gauss-Legendre rule, by Newton's
/// method on the Legendre polynomial of degree [`NODES`].
fn gauss_legendre() -> [(f64, f64); NODES] {
    let n = NODES as f64;
    let mut rule = [(0.0, 0.0); NODES];
    for i in 0..NODES.div_ceil(2) {
        let mut x = (PI * (i as f64 + 0.75) / (n + 0.5)).cos();
        let mut derivative = 0.0;
        for _ in 0..100 {
            // Legendre recurrence up to degree n at x.
            let (mut current, mut previous) = (1.0, 0.0);
            for j in 1..=NODES {
                let j = j as f64;
                let next = ((2.0 * j - 1.0) * x * current - (j - 1.0) * previous) / j;
                previous = current;
                current = next;
            }
            derivative = n * (x * current - previous) / (x * x - 1.0);
            let step = current / derivative;
            x -= step;
            if step.abs() < 1.0e-15 {
                break;
            }
        }
        let weight = 2.0 / ((1.0 - x * x) * derivative * derivative);
        rule[i] = (x, weight);
        rule[NODES - 1 - i] = (-x, weight);
    }
    rule
}

#[cfg(test)]
#[path = "../../tests/unit/scene/partitions.rs"]
mod tests;
