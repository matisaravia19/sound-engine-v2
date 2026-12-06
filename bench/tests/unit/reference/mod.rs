use super::*;
use glam::vec3;

#[test]
fn reflection_gain_follows_the_admittance_and_the_angle() {
    use sound_engine::scene::Complex as EngineComplex;
    // Y = 1/9 reflects (1 - 1/9) / (1 + 1/9) = 0.8 at normal incidence.
    let surface = geometric::Surface::opaque([EngineComplex::real(1.0 / 9.0); BAND_COUNT]);
    let gain = reflection_gain(&surface, 1.0);
    for band in gain {
        assert!((band.re - 0.8).abs() < 1.0e-6 && band.im.abs() < 1.0e-9);
    }
    // At grazing incidence any non-rigid surface inverts the pressure.
    assert!((reflection_gain(&surface, 1.0e-9)[0].re + 1.0).abs() < 1.0e-3);
    assert_eq!(gain_power(gain, 0), UNITY);
    assert!((gain_power(gain, 2)[0].re - 0.64).abs() < 1.0e-6);
    // A rigid surface reflects fully at every angle.
    let rigid = reflection_gain(&geometric::Surface::rigid(), 1.0e-9);
    assert!((rigid[3].re - 1.0).abs() < 1.0e-12);
}

#[test]
fn parallel_planes_have_one_direct_path_and_two_first_reflections() {
    let arrivals =
        images::parallel_planes(10.0, vec3(2.0, 0.0, 0.0), vec3(7.0, 0.0, 0.0), 1, &|_| {
            UNITY
        });
    let mut lengths: Vec<f64> = arrivals.iter().map(|a| a.length).collect();
    lengths.sort_by(f64::total_cmp);
    assert_eq!(lengths, [5.0, 9.0, 11.0]);
}

#[test]
fn a_box_has_six_first_order_images() {
    let arrivals = images::shoebox(
        vec3(10.0, 8.0, 6.0),
        vec3(2.0, 2.0, 2.0),
        vec3(7.0, 5.0, 3.0),
        1,
        &|_| UNITY,
    );
    assert_eq!(arrivals.len(), 7);
}

#[test]
fn thirty_reflections_reach_every_rigid_room_image_in_the_window() {
    // The rigid-room case traces thirty reflections: every image that
    // arrives inside its response must have at most that order.
    let (size, source, listener) = (
        vec3(10.0, 8.0, 6.0),
        vec3(2.1, 2.7, 2.2),
        vec3(7.4, 5.9, 3.8),
    );
    let max_length = 16_384.0 / 48_000.0 * SPEED_OF_SOUND;
    let window = images::rigid_shoebox_within(size, source, listener, max_length);
    let ordered = images::shoebox(size, source, listener, 30, &|_| UNITY)
        .into_iter()
        .filter(|arrival| arrival.length <= max_length)
        .count();
    assert!(window.len() > 1_000);
    assert_eq!(window.len(), ordered);
}
