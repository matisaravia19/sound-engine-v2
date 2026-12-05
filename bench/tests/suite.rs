//! The benchmark cases as functional tests: every group at the default
//! settings, every check asserted. They need a ray-tracing GPU, so they are
//! ignored by default:
//!
//! ```text
//! cargo test --release -p bench --test suite -- --ignored
//! ```

use bench::case::Settings;
use bench::run;
use sound_engine::gpu::backend::VkBackend;
use std::sync::{Arc, Mutex};

/// Seeds every test runs: a listener hears one trace, so each must hold.
const SEEDS: [u32; 2] = [7, 8];

/// Vulkan tests run one at a time, whatever the test thread count.
static GPU: Mutex<()> = Mutex::new(());

fn check(group: &str) {
    let _guard = GPU.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let gpu = Arc::new(VkBackend::new().expect("a ray-tracing GPU"));
    let cases: Vec<_> = bench::cases::all()
        .into_iter()
        .filter(|case| case.group == group)
        .collect();
    assert!(!cases.is_empty(), "no cases in group {group}");
    let rows = run::run(&gpu, &cases, &[Settings::default()], &SEEDS, |_| {});
    let failures: Vec<String> = run::failures(&rows)
        .into_iter()
        .map(run::describe)
        .collect();
    assert!(
        failures.is_empty(),
        "{} failed checks:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
#[ignore = "requires a ray-tracing GPU"]
fn direct() {
    check("direct");
}

#[test]
#[ignore = "requires a ray-tracing GPU"]
fn arrivals() {
    check("arrivals");
}

#[test]
#[ignore = "requires a ray-tracing GPU"]
fn diffuse() {
    check("diffuse");
}

#[test]
#[ignore = "requires a ray-tracing GPU"]
fn reflection() {
    check("reflection");
}

#[test]
#[ignore = "requires a ray-tracing GPU"]
fn diffraction() {
    check("diffraction");
}

#[test]
#[ignore = "requires a ray-tracing GPU"]
fn convolution() {
    check("convolution");
}
