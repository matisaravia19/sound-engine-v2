use super::*;
use crate::scene::BAND_COUNT;

#[test]
fn a_half_transmitting_divider_has_a_limp_panels_phases() {
    // Half let through gives b = 1: the panel reflects 1 / (1 - j) and
    // passes -j / (1 - j), at PI / 4 and -PI / 4.
    let loss = 10.0 * 2.0_f32.log10();
    let divider = divider(6, [0.6; BAND_COUNT], [loss; BAND_COUNT], [0.0; BAND_COUNT]);
    let phase = |value: Complex| value.im.atan2(value.re);
    let quarter = std::f32::consts::FRAC_PI_4;
    assert!((phase(divider.reflection[0]) - quarter).abs() < 1.0e-5);
    assert!((phase(divider.transmission[0]) + quarter).abs() < 1.0e-5);
    assert!((divider.reflection[0].norm_sqr() - 0.4).abs() < 1.0e-5);
    assert!((divider.transmission[0].norm_sqr() - 0.5).abs() < 1.0e-5);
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
