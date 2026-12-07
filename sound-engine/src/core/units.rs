//! Physical constants shared by every module.

use crate::scene::BandValues;

/// Speed of sound in the propagation medium, in meters per second.
///
/// The engine models homogeneous air, so a single constant converts path
/// lengths to arrival delays for every module that needs it. Air absorption,
/// when enabled, only attenuates (see [`AIR_ATTENUATION_DB_PER_KM`]).
pub const SPEED_OF_SOUND_METERS_PER_SECOND: f32 = 343.0;

/// Pure-tone attenuation of air in decibels per kilometer at each octave
/// centre of [`crate::scene::BAND_CENTERS_HZ`], from ISO 9613-1 for air at
/// 20 degrees Celsius, 50% relative humidity and one standard atmosphere.
pub const AIR_ATTENUATION_DB_PER_KM: BandValues = [
    0.1206, 0.4398, 1.3097, 2.7281, 4.6647, 9.887, 29.6655, 105.2909,
];
