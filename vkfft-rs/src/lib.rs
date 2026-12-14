//! Power-of-two audio FFT plans with explicit external resource lifetimes.
#![warn(missing_docs)]

mod error;
mod ffi;

pub use error::FftError;
/// Plan configuration, ownership, and command recording.
pub mod plan;
