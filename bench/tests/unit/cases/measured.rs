use super::*;

#[test]
fn a_unit_impulse_has_zero_db_in_every_third_octave() {
    let mut wave = vec![0.0; 1_764];
    wave[10] = 1.0;
    for level in levels(&wave, wave.len()) {
        assert!(level.abs() < 1.0e-9, "{level}");
    }
}

#[test]
fn goertzel_matches_the_direct_dft() {
    let wave: Vec<f64> = (0..500)
        .map(|n| (n as f64 * 0.37).sin() * (-(n as f64) / 200.0).exp())
        .collect();
    for bin in [3, 100, 1_000] {
        let w = 2.0 * PI * bin as f64 / ANALYSIS_LENGTH as f64;
        let (re, im) = wave
            .iter()
            .enumerate()
            .fold((0.0, 0.0), |(re, im), (n, x)| {
                (re + x * (w * n as f64).cos(), im - x * (w * n as f64).sin())
            });
        let exact = re * re + im * im;
        assert!(
            (bin_power(&wave, bin) - exact).abs() < 1.0e-9 * exact.max(1.0),
            "bin {bin}"
        );
    }
}

#[test]
fn the_source_response_is_applied_and_advanced() {
    // An impulse at sample 5 through a two-tap source, advanced by 2.
    let mut ir = vec![0.0; 20];
    ir[5] = 1.0;
    let out = through_source(&ir, &[0.5, 0.25], 2, 6);
    assert_eq!(out, vec![0.0, 0.0, 0.0, 0.5, 0.25, 0.0]);
}
