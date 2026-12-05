use super::*;
use crate::reference::UNITY;

#[test]
fn a_single_impulse_has_the_same_level_as_its_exact_arrival() {
    // One unit arrival at 1 m is 1/1 m pressure at any frequency: 0 dB.
    let bands = Bands::new();
    let exact = bands.exact(&[Arrival::spherical(1.0)]);
    let mut ir = vec![0.0; 480];
    ir[140] = 1.0;
    let traced = bands.traced(&ir, 48_000);
    for band in 0..BAND_COUNT {
        assert!(exact[band].abs() < 1.0e-9);
        assert!(traced[band].abs() < 1.0e-6);
    }
}

#[test]
fn two_arrivals_half_a_period_apart_cancel_at_that_frequency() {
    // Equal arrivals 24 samples apart at 48 kHz cancel at 1 kHz, so the
    // 1 kHz band loses far more than the bands around it.
    let bands = Bands::new();
    let delay = 24.0 / 48_000.0 * SPEED_OF_SOUND;
    let pair = [
        Arrival {
            length: 1.0,
            pressure: 1.0,
            gain: UNITY,
        },
        Arrival {
            length: 1.0 + delay,
            pressure: 1.0,
            gain: UNITY,
        },
    ];
    let levels = bands.exact(&pair);
    assert!(
        levels[4] < levels[3] - 3.0 && levels[4] < levels[5] - 3.0,
        "{levels:?}"
    );
}

#[test]
fn percentile_and_l2_follow_their_definitions() {
    let mut values = [3.0, 1.0, 2.0, 5.0, 4.0];
    assert_eq!(percentile(&mut values, 0.5), 3.0);
    assert_eq!(percentile(&mut values, 1.0), 5.0);
    assert!(percentile(&mut [], 0.5).is_nan());
    assert!((relative_l2(&[1.1, 0.0], &[1.0, 0.0]) - 0.1).abs() < 1.0e-6);
}
