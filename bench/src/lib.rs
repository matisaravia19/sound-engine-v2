//! Benchmark cases with exact answers, the runner that sweeps them over
//! engine settings, and the scene builders the sandbox shares.
//!
//! The same cases serve as functional tests (`tests/suite.rs`, default
//! settings, tolerances asserted) and as the benchmark suite (the `bench`
//! binary, any settings, results written to CSV).
#![warn(missing_docs)]

pub mod analysis;
pub mod case;
pub mod cases;
pub mod reference;
pub mod run;
pub mod scenes;
