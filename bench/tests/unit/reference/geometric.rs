use super::*;

const FAR: f64 = 1.0e3;

#[test]
fn a_right_angle_corner_has_its_three_known_images() {
    // A 90 degree corner has exactly three images up to any order: one per
    // wall and the corner image, which both orders reach as one path.
    let mut layout = Layout::default();
    let surface = layout.surface(Surface::mirror([0.0; BAND_COUNT], [0.0; BAND_COUNT]));
    let corner = DVec3::new(0.0, 0.0, -60.0);
    layout.quad(
        Frame::IDENTITY,
        corner,
        DVec3::X * 60.0,
        DVec3::Z * 120.0,
        surface,
    );
    layout.quad(
        Frame::IDENTITY,
        corner,
        DVec3::Y * 60.0,
        DVec3::Z * 120.0,
        surface,
    );
    let source = DVec3::new(1.0, 2.0, 0.0);
    let listener = DVec3::new(3.0, 1.5, 0.5);
    let images = layout.images(source, listener, 4, FAR, BAND_COUNT);
    let mut lengths: Vec<f64> = images.arrivals.iter().map(|image| image.length).collect();
    lengths.sort_by(f64::total_cmp);
    let mut expected: Vec<f64> = [
        source,
        DVec3::new(1.0, -2.0, 0.0),
        DVec3::new(-1.0, 2.0, 0.0),
        DVec3::new(-1.0, -2.0, 0.0),
    ]
    .map(|image| image.distance(listener))
    .to_vec();
    expected.sort_by(f64::total_cmp);
    assert_eq!(lengths.len(), expected.len(), "{lengths:?}");
    for (length, exact) in lengths.iter().zip(&expected) {
        assert!(
            (length - exact).abs() < 1.0e-9,
            "{lengths:?} vs {expected:?}"
        );
    }
}

#[test]
fn a_closed_panel_is_entered_once_and_never_reflects_inside() {
    let mut layout = Layout::default();
    let surface = layout.surface(Surface::panel([0.25; BAND_COUNT], [-0.5; BAND_COUNT]));
    layout.cuboid(
        Frame::IDENTITY,
        DVec3::new(-0.1, -5.0, -5.0),
        DVec3::new(0.1, 5.0, 5.0),
        surface,
        true,
    );
    let images = layout.images(
        DVec3::new(-1.0, 0.0, 0.0),
        DVec3::new(1.0, 0.0, 0.0),
        3,
        FAR,
        BAND_COUNT,
    );
    assert_eq!(images.arrivals.len(), 1);
    let direct = images.arrivals[0].amplitude[0];
    assert!((direct.abs() - 0.5 / 2.0).abs() < 1.0e-12);
    assert!((direct.arg() + 0.5).abs() < 1.0e-12);
}

#[test]
fn merged_bands_average_energy_and_phase_over_their_octaves() {
    // Three bands cover octaves 0-1, 2-4 and 5-7.
    let surface = Surface::mirror(
        [0.0, 0.2, 0.1, 0.3, 0.5, 0.2, 0.4, 0.6],
        [0.2, 0.4, 3.0, -3.0, 3.1, 0.0, 0.3, 0.6],
    );
    let factors = surface.factors(3);
    assert_eq!(
        [octaves(0, 3), octaves(1, 3), octaves(2, 3)],
        [0..2, 2..5, 5..8]
    );
    assert!((factors.reflection[0].abs() - 0.9_f64.sqrt()).abs() < 1.0e-6);
    assert!((factors.reflection[0].arg() - 0.3).abs() < 1.0e-6);
    // Phases near +pi and -pi average to pi, not zero.
    assert!(factors.reflection[1].arg().abs() > 3.0);
    assert!((band_center_hz(1, 3) - 500.0).abs() < 1.0e-9);
    assert_eq!(surface.factors(BAND_COUNT).reflection.len(), BAND_COUNT);
}
