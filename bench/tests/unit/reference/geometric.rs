use super::*;

const FAR: f64 = 1.0e3;

#[test]
fn a_right_angle_corner_has_its_three_known_images() {
    // A 90 degree corner has exactly three images up to any order: one per
    // wall and the corner image, which both orders reach as one path.
    let mut layout = Layout::default();
    let surface = layout.surface(Surface::rigid());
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
    // Transmits 0.5 at phase -0.5 at normal incidence, the angle crossed here.
    let surface = layout.surface(Surface::matched_panel(
        [Complex::from_polar(0.5, -0.5); BAND_COUNT],
    ));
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
    assert!((direct.abs() - 0.5 / 2.0).abs() < 1.0e-6);
    assert!((direct.arg() + 0.5).abs() < 1.0e-6);
}

#[test]
fn merged_bands_average_energy_and_phase_over_their_octaves() {
    // Three bands cover octaves 0-1, 2-4 and 5-7. Admittances chosen so that
    // each octave reflects sqrt(1 - a) exp(j phase) at normal incidence.
    let absorption = [0.0, 0.2, 0.1, 0.3, 0.5, 0.2, 0.4, 0.6];
    let phase = [0.2, 0.4, 3.0, -3.0, 3.1, 0.0, 0.3, 0.6];
    let surface = Surface::opaque(std::array::from_fn(|octave| {
        let r = Complex::from_polar(f64::sqrt(1.0 - absorption[octave]), phase[octave]);
        to_engine(divide(Complex::ONE - r, Complex::ONE + r))
    }));
    let factors = surface.factors(3, 1.0);
    assert_eq!(
        [octaves(0, 3), octaves(1, 3), octaves(2, 3)],
        [0..2, 2..5, 5..8]
    );
    assert!((factors.reflection[0].abs() - 0.9_f64.sqrt()).abs() < 1.0e-5);
    assert!((factors.reflection[0].arg() - 0.3).abs() < 1.0e-5);
    // Phases near +pi and -pi average to pi, not zero.
    assert!(factors.reflection[1].arg().abs() > 3.0);
    assert!((band_center_hz(1, 3) - 500.0).abs() < 1.0e-9);
    assert_eq!(
        surface.factors(BAND_COUNT, 1.0).reflection.len(),
        BAND_COUNT
    );
}

#[test]
fn a_lambert_plane_returns_half_the_energy_of_a_point_at_its_height() {
    // Source and listener together at height h over an endless white
    // Lambert plane: cos^2 / (PI r^4) over the plane, with r^2 = h^2 + rho^2,
    // integrates to 1 / (2 h^2).
    let mut layout = Layout::default();
    let surface = layout.surface(Surface {
        scattering: [1.0; BAND_COUNT],
        ..Surface::rigid()
    });
    layout.plane(Frame::IDENTITY, 0.0, 200.0, surface);
    let height = 1.0;
    let point = DVec3::new(0.0, 0.0, height);
    let energy = layout.lambert_energy(0, point, point, 1, 1, 1000, 2000, 2000);
    let total: f64 = energy[0].iter().sum();
    let exact = 1.0 / (2.0 * height * height);
    assert!((total / exact - 1.0).abs() < 0.02, "{total} vs {exact}");
}

#[test]
fn a_lambert_leg_through_a_panel_carries_its_transmitted_energy() {
    // One patch, so one leg direction: a closed panel above it scales the
    // diffuse energy by the panel's transmitted energy at that leg's angle.
    let mut open = Layout::default();
    let white = Surface {
        scattering: [1.0; BAND_COUNT],
        ..Surface::rigid()
    };
    let surface = open.surface(white);
    open.plane(Frame::IDENTITY, 0.0, 2.0, surface);
    let mut covered = open.clone();
    let panel = Surface::matched_panel([Complex::from_polar(0.6, -0.4); BAND_COUNT]);
    let index = covered.surface(panel);
    covered.cuboid(
        Frame::IDENTITY,
        DVec3::new(-50.0, -50.0, 3.0),
        DVec3::new(50.0, 50.0, 3.2),
        index,
        true,
    );
    let (source, listener) = (DVec3::new(0.5, 0.0, 5.0), DVec3::new(-0.5, 0.2, 1.0));
    let total = |layout: &Layout| -> f64 {
        layout.lambert_energy(0, source, listener, 1, 1, 1000, 1000, 1)[0]
            .iter()
            .sum()
    };
    let ratio = total(&covered) / total(&open);
    let cos = source.normalize().z;
    let expected = panel.transmitted_energy(1, cos)[0];
    assert!(expected < 0.36 && expected > 0.2, "{expected}");
    assert!((ratio - expected).abs() < 1.0e-9, "{ratio} vs {expected}");
}
