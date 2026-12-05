use super::*;
use crate::analysis::Bands;
use crate::reference::SPEED_OF_SOUND;

fn transfer(arrivals: &[Arrival], frequency: f64) -> Complex {
    let k = 2.0 * PI * frequency / SPEED_OF_SOUND;
    arrivals.iter().fold(Complex::ZERO, |sum, a| {
        sum + Complex::from_polar(a.pressure, -k * a.length)
    })
}

#[test]
fn the_midpoint_rule_has_converged_at_8_khz() {
    let source = EdgePoint {
        theta: 0.2,
        radius: 3.6,
        z: 0.0,
    };
    let receiver = EdgePoint {
        theta: 4.5,
        radius: 3.6,
        z: 0.0,
    };
    let nu = 2.0 / 3.0;
    let coarse = transfer(
        &first_order(nu, source, receiver, (-20.0, 20.0), 32_768),
        8_000.0,
    );
    let fine = transfer(
        &first_order(nu, source, receiver, (-20.0, 20.0), 65_536),
        8_000.0,
    );
    let error = ((coarse.re - fine.re).hypot(coarse.im - fine.im)) / fine.power().sqrt();
    assert!(error < 1.0e-4, "relative quadrature error {error}");
}

#[test]
fn the_edge_carries_half_the_direct_sound_at_the_shadow_boundary() {
    // Just inside the shadow the earliest edge arrivals add half the direct
    // sound; just outside they take half away, so the total stays continuous
    // where a thin screen starts to block the direct path.
    let (radius_a, radius_b, theta_a) = (2.0, 3.0, 1.0);
    let onset = radius_a + radius_b;
    let early = |theta_b: f64| {
        let source = EdgePoint {
            theta: theta_a,
            radius: radius_a,
            z: 0.0,
        };
        let receiver = EdgePoint {
            theta: theta_b,
            radius: radius_b,
            z: 0.0,
        };
        // Edge points whose path is at most 5 cm longer than the onset.
        let reach = ((onset + 0.05_f64).powi(2) - onset * onset).sqrt();
        first_order(0.5, source, receiver, (-reach, reach), 400_000)
            .iter()
            .filter(|a| a.length < onset + 0.05)
            .map(|a| a.pressure)
            .sum::<f64>()
            * onset
    };
    let boundary = theta_a + PI;
    let shadowed = early(boundary + 0.02);
    let lit = early(boundary - 0.02);
    assert!((shadowed - 0.5).abs() < 0.06, "shadow side {shadowed}");
    assert!((lit + 0.5).abs() < 0.1, "lit side {lit}");
}

#[test]
fn the_adaptive_quadrature_matches_the_midpoint_rule_to_first_order() {
    // The second-order integrator's grid and summation, run on a first-order
    // edge term, must agree with the plain midpoint rule.
    let bands = Bands::new();
    let source = EdgePoint {
        theta: 0.35 * PI,
        radius: 2.5,
        z: 0.0,
    };
    for theta in [1.45 * PI, 1.7 * PI] {
        let receiver = EdgePoint {
            theta,
            radius: 3.5,
            z: 0.6,
        };
        let midpoint = bands.exact(&first_order(0.5, source, receiver, (-30.0, 30.0), 65_536));
        let adaptive = integral_levels(
            &[first_order_integral(0.5, source, receiver)],
            (-30.0, 30.0),
            Resolution::DEFAULT,
            &bands,
        );
        for band in 0..BAND_COUNT {
            assert!(
                (midpoint[band] - adaptive[band]).abs() < 0.01,
                "band {band}: midpoint {} dB, adaptive {} dB",
                midpoint[band],
                adaptive[band]
            );
        }
    }
}
