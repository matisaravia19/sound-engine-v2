//! Scene builders shared by the benchmark cases and the sandbox.

pub mod bell_box;
pub mod bras;
pub mod edges;
pub mod geometry;

mod text;
pub use text::{PositionPair, read_positions, read_scene};
