use super::*;
use crate::scene::BAND_COUNT;

#[test]
fn presets_are_passive_dividers_that_lag_a_quarter_period() {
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
            assert_eq!((r.im, t.re), (0.0, 0.0));
            assert!(t.im < 0.0);
            // A quarter period apart, |R + T|^2 = |R - T|^2 = |R|^2 + |T|^2.
            assert!(r.norm_sqr() + t.norm_sqr() <= 1.0 + 1.0e-6);
        }
    }
}
