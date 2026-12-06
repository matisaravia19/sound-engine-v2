use super::*;

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1.0e-6
}

#[test]
fn builders_turn_energy_fractions_into_pressure_factors() {
    let rigid = Material::rigid(3);
    assert_eq!(rigid.reflection, [Complex::real(1.0); BAND_COUNT]);
    assert_eq!(rigid.transmission, [Complex::ZERO; BAND_COUNT]);

    let opaque = Material::from_absorption(4, [0.36; BAND_COUNT], [0.2; BAND_COUNT]);
    assert!(close(opaque.reflection[0].re, 0.8) && opaque.reflection[0].im == 0.0);
    assert_eq!(opaque.transmission, [Complex::ZERO; BAND_COUNT]);
    assert_eq!(opaque.scattering, [0.2; BAND_COUNT]);

    let phased = Material::new(
        5,
        [0.5; BAND_COUNT],
        [0.0; BAND_COUNT],
        [0.25; BAND_COUNT],
        [0.3; BAND_COUNT],
        [-1.0; BAND_COUNT],
    );
    assert!(close(phased.reflection[2].norm_sqr(), 0.5));
    assert!(close(
        phased.reflection[2].im.atan2(phased.reflection[2].re),
        0.3
    ));
    assert!(close(phased.transmission[2].norm_sqr(), 0.25));
    assert!(close(
        phased.transmission[2].im.atan2(phased.transmission[2].re),
        -1.0
    ));
}

#[test]
fn mass_divider_phases_are_a_limp_panels() {
    // b = 1 lets half through: the panel reflects 1 / (1 - j) and passes
    // -j / (1 - j), at PI / 4 and -PI / 4.
    let divider =
        Material::mass_divider(6, [0.6; BAND_COUNT], [0.0; BAND_COUNT], [0.5; BAND_COUNT]);
    let quarter = std::f32::consts::FRAC_PI_4;
    assert!(close(
        divider.reflection[0].im.atan2(divider.reflection[0].re),
        quarter
    ));
    assert!(close(
        divider.transmission[0].im.atan2(divider.transmission[0].re),
        -quarter
    ));
    assert!(close(divider.reflection[0].norm_sqr(), 0.4));
    assert!(close(divider.transmission[0].norm_sqr(), 0.5));
}

#[test]
fn presets_are_passive_dividers_that_lag() {
    for preset in [
        Material::concrete_block_wall(5),
        Material::drywall_wall(5),
        Material::solid_wood_door(5),
        Material::hollow_wood_door(5),
        Material::single_glazed_window(5),
        Material::double_glazed_window(5),
    ] {
        for band in 0..BAND_COUNT {
            let (r, t) = (preset.reflection[band], preset.transmission[band]);
            assert!(r.norm_sqr() + t.norm_sqr() <= 1.0 + 1.0e-6);
            assert!(t.norm_sqr() > 0.0 && t.im < 0.0);
        }
    }
}
