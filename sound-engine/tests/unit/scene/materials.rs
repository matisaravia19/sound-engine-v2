use super::*;

#[test]
fn fitted_admittance_reproduces_the_tabulated_absorption() {
    for absorption in [0.0, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95] {
        let y = admittance_from_absorption(absorption);
        assert_eq!(y.im, 0.0);
        let fitted = random_incidence_absorption(f64::from(y.re));
        assert!(
            (fitted - f64::from(absorption)).abs() < 1.0e-5,
            "{absorption} gave {fitted}"
        );
    }
}

#[test]
fn fitted_admittance_takes_the_stiff_branch_and_caps_at_the_peak() {
    assert!(admittance_from_absorption(0.9).re < PEAK_ADMITTANCE as f32);
    let peak = admittance_from_absorption(1.0);
    assert!((f64::from(peak.re) - PEAK_ADMITTANCE).abs() < 1.0e-6);
    assert!((peak_random_incidence_absorption() - 0.951).abs() < 1.0e-3);
    assert!(admittance_from_absorption(f32::NAN).re.is_nan());
}

#[test]
fn limp_panel_follows_the_normal_incidence_mass_law() {
    // T = Y / (1 + Y) at normal incidence with a rigid even part, which is
    // 1 / (1 + j omega m / (2 rho c)).
    let (mass, frequency) = (10.0, 500.0);
    let y = limp_panel_admittance(mass, frequency);
    let ratio = TAU * f64::from(frequency) * f64::from(mass) / (2.0 * f64::from(AIR_IMPEDANCE));
    assert_eq!(y.re, 0.0);
    assert!((f64::from(-y.im) - 1.0 / ratio).abs() < 1.0e-6);
}

#[test]
fn builders_set_both_admittances() {
    let rigid = Material::rigid(3);
    assert_eq!(rigid.even_admittance, [Complex::ZERO; BAND_COUNT]);
    assert_eq!(rigid.odd_admittance, rigid.even_admittance);

    let opaque = Material::from_absorption(4, [0.3; BAND_COUNT], [0.2; BAND_COUNT]);
    assert_eq!(opaque.even_admittance, opaque.odd_admittance);
    assert_eq!(opaque.scattering, [0.2; BAND_COUNT]);
}

#[test]
fn presets_are_passive_mass_like_dividers() {
    for preset in [
        Material::concrete_block_wall(5),
        Material::drywall_wall(5),
        Material::solid_wood_door(5),
        Material::hollow_wood_door(5),
        Material::single_glazed_window(5),
        Material::double_glazed_window(5),
    ] {
        for band in 0..BAND_COUNT {
            let (even, odd) = (preset.even_admittance[band], preset.odd_admittance[band]);
            assert!(even.re >= 0.0 && even.im == 0.0);
            assert_eq!(even.re, odd.re);
            assert!(odd.im < 0.0);
        }
    }
}
