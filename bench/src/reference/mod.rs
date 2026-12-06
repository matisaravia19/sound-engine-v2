//! Exact solutions the traced responses are compared with.
//!
//! Nothing here calls the engine: every reference is computed in `f64` from
//! its closed form or from a converged quadrature, so a disagreement points
//! at the tracer, not at shared code.

pub mod btm;
pub mod geometric;
pub mod images;
pub mod wedge;

use sound_engine::scene::BAND_COUNT;
use std::ops::{Add, AddAssign, Mul, Sub};

/// Speed of sound in m/s that every reference assumes, the engine's value.
pub const SPEED_OF_SOUND: f64 = 343.0;

/// A complex number, enough for transfer functions.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex {
    /// Zero.
    pub const ZERO: Self = Self {
        re: 0.0,
        im: 0.0,
    };
    /// One.
    pub const ONE: Self = Self {
        re: 1.0,
        im: 0.0,
    };

    /// `magnitude * exp(j * phase)`.
    pub fn from_polar(magnitude: f64, phase: f64) -> Self {
        let (sin, cos) = phase.sin_cos();
        Self {
            re: magnitude * cos,
            im: magnitude * sin,
        }
    }

    /// Squared magnitude.
    pub fn power(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Magnitude.
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Phase in radians, in `[-pi, pi]`.
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }
}

impl Add for Complex {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl AddAssign for Complex {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Complex {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Mul for Complex {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl Mul<f64> for Complex {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self {
            re: self.re * rhs,
            im: self.im * rhs,
        }
    }
}

/// Pressure gain per octave band of `sound_engine::scene::BAND_CENTERS_HZ`.
pub type BandGain = [Complex; BAND_COUNT];

/// The gain of a path that no surface changes.
pub const UNITY: BandGain = [Complex::ONE; BAND_COUNT];

/// One delayed point arrival of an exact response: at frequency `f` in
/// octave band `b` it contributes `pressure * gain[b] * exp(-j k length)`,
/// with `k = 2 pi f / c`.
#[derive(Debug, Clone, Copy)]
pub struct Arrival {
    /// Path length in meters, which sets the delay.
    pub length: f64,
    /// Real pressure, spreading included (`1 / length` for a free path).
    pub pressure: f64,
    /// Octave-band gain of the surfaces along the path.
    pub gain: BandGain,
}

impl Arrival {
    /// A spherical wave from a unit monopole over `length` meters.
    pub fn spherical(length: f64) -> Self {
        Self {
            length,
            pressure: 1.0 / length,
            gain: UNITY,
        }
    }

    /// The same arrival after surfaces that multiply it by `gain`.
    pub fn times(mut self, gain: BandGain) -> Self {
        for (own, other) in self.gain.iter_mut().zip(gain) {
            *own = *own * other;
        }
        self
    }
}

/// Mirror reflection gain per octave of `surface` for a plane wave meeting
/// it at an angle of cosine `cos`: `sqrt(1 - s) R` (see
/// [`geometric::Surface::response`]).
pub fn reflection_gain(surface: &geometric::Surface, cos: f64) -> BandGain {
    std::array::from_fn(|octave| {
        let mirror = (1.0 - f64::from(surface.scattering[octave]))
            .max(0.0)
            .sqrt();
        surface.response(octave, cos).0 * mirror
    })
}

/// Transmission gain per octave of `surface` for a plane wave entering it
/// at an angle of cosine `cos`.
pub fn transmission_gain(surface: &geometric::Surface, cos: f64) -> BandGain {
    std::array::from_fn(|octave| surface.response(octave, cos).1)
}

/// `gain` applied `order` times.
pub fn gain_power(gain: BandGain, order: u32) -> BandGain {
    let mut result = UNITY;
    for _ in 0..order {
        for (own, other) in result.iter_mut().zip(gain) {
            *own = *own * other;
        }
    }
    result
}

#[cfg(test)]
#[path = "../../tests/unit/reference/mod.rs"]
mod tests;
