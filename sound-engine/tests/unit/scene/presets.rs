use super::*;
use crate::scene::BAND_COUNT;

#[test]
fn presets_are_passive_dividers_with_a_limp_panels_phases() {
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
            // The reflection leads by asin |T|, as a limp panel letting
            // through the same energy does.
            let lead = r.im.atan2(r.re);
            assert!((lead - t.norm_sqr().sqrt().asin()).abs() < 1.0e-3);
            // The transmission is a quarter period behind, so
            // |R + T|^2 = |R - T|^2 = |R|^2 + |T|^2.
            assert!((r.re * t.re + r.im * t.im).abs() < 1.0e-6);
            assert!(t.im < 0.0);
            assert!(r.norm_sqr() + t.norm_sqr() <= 1.0 + 1.0e-6);
        }
    }
}
