//! Physical constants shared by every module.

/// Speed of sound in the propagation medium, in meters per second.
///
/// The engine models homogeneous air, so a single constant converts path
/// lengths to arrival delays for every module that needs it. Air absorption,
/// when enabled, only attenuates (see `AirConditions`).
pub const SPEED_OF_SOUND_METERS_PER_SECOND: f32 = 343.0;
