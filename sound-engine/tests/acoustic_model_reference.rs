//! Independent CPU calculations of acoustic estimator properties.
//!
//! These checks cover the UBD deflection density, the source-sphere detector
//! and binaural formulas. Actual GPU transport is exercised by
//! `listener_backward_validation` and the hardware tests; the reference
//! calculations here never execute the shaders.

use glam::Vec3;
use std::f64::consts::PI;

const SPEED_OF_SOUND_METERS_PER_SECOND: f32 = 343.0;

/// UBD deflection density for k = 2 sqrt(2) b over [-PI, PI]; mirrors `ubdDensity`.
fn ubd_density(k: f64, eps: f64) -> f64 {
    if k < 1.0e-4 {
        return 1.0 / (2.0 * PI);
    }
    k / (2.0 * (k * PI).atan()) / (1.0 + (k * eps).powi(2))
}

/// Inverse cumulative distribution of `ubd_density`; mirrors `sampleUbdDeflection`.
fn sample_ubd_deflection(k: f64, uniform_sample: f64) -> f64 {
    let centered = 2.0 * uniform_sample - 1.0;
    if k < 1.0e-4 {
        return centered * PI;
    }
    (centered * (k * PI).atan()).tan() / k
}

fn integrate(steps: usize, low: f64, high: f64, f: impl Fn(f64) -> f64) -> f64 {
    let step = (high - low) / steps as f64;
    (0..steps).map(|i| f(low + (i as f64 + 0.5) * step)).sum::<f64>() * step
}

fn analytic_binaural_estimate(
    lateral: f32,
    head_radius_meters: f32,
    max_ild_db: f32,
    sample_rate: u32,
) -> ([f32; 2], [f32; 2]) {
    let lateral = lateral.clamp(-1.0, 1.0);
    let absolute_lateral = lateral.abs();
    let itd_seconds = lateral.signum() * head_radius_meters / SPEED_OF_SOUND_METERS_PER_SECOND
        * (absolute_lateral.asin() + absolute_lateral);
    let half_itd_samples = 0.5 * itd_seconds * sample_rate as f32;
    let far_to_near = 10.0_f32.powf(-max_ild_db * absolute_lateral / 20.0);
    let near_factor = (1.0 + far_to_near * far_to_near).sqrt().recip();
    let far_factor = far_to_near * near_factor;
    let gains = if lateral < 0.0 {
        [near_factor, far_factor]
    } else if lateral > 0.0 {
        [far_factor, near_factor]
    } else {
        [near_factor, near_factor]
    };
    ([half_itd_samples, -half_itd_samples], gains)
}

#[test]
fn ubd_density_is_normalized_over_the_full_circle() {
    for k in [0.0, 1.0e-5, 0.1, 1.0, 10.0, 1000.0] {
        let total = integrate(200_000, -PI, PI, |eps| ubd_density(k, eps));
        assert!((total - 1.0).abs() < 1.0e-4, "k={k}: integral {total}");
    }
}

#[test]
fn ubd_density_narrows_as_the_apparent_slit_widens() {
    // Probability of deflecting by more than 30 degrees falls as k grows,
    // i.e. as rays pass farther from the edge or the wavelength shrinks.
    let wide = |k: f64| 1.0 - integrate(20_000, -PI / 6.0, PI / 6.0, |eps| ubd_density(k, eps));
    assert!(wide(0.0) > wide(1.0) && wide(1.0) > wide(10.0) && wide(10.0) > wide(100.0));
}

#[test]
fn ubd_sampler_inverts_the_density() {
    for k in [0.0, 0.5, 5.0, 50.0] {
        for eps in [-3.0, -0.4, 0.0, 0.01, 1.2, 3.1] {
            // The sampler maps u to eps; the density's CDF must map eps back to u.
            let cdf = integrate(100_000, -PI, eps, |x| ubd_density(k, x));
            let sampled = sample_ubd_deflection(k, cdf);
            assert!((sampled - eps).abs() < 1.0e-3, "k={k}, eps={eps}: {sampled}");
        }
    }
}

#[test]
fn band_mixture_weights_keep_every_band_energy() {
    // One band proposes the deflection; each band is weighted by its density
    // over the mixture. The expected weight of every band is then one.
    let k = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4];
    let mixture = |eps: f64| k.iter().map(|&k| ubd_density(k, eps)).sum::<f64>() / k.len() as f64;
    for &band in &k {
        let expected = integrate(400_000, -PI, PI, |eps| {
            mixture(eps) * ubd_density(band, eps) / mixture(eps)
        });
        assert!((expected - 1.0).abs() < 1.0e-4, "k={band}: {expected}");
    }
}

#[test]
fn source_sphere_chord_estimator_recovers_inverse_square_energy() {
    // Integrates the detector weight chord / volume over the listener sphere
    // of directions for a source at distance d; mirrors `detectSource`. The
    // sphere spans a fixed angle, radius = angle * d. The estimate is the mean
    // of 1/rho^2 over the sphere, which exceeds 1/d^2 by about angle^2 / 5.
    let angle = 0.06_f64;
    for distance in [0.5_f64, 2.0, 10.0, 50.0] {
        let radius = angle * distance;
        let volume = 4.0 / 3.0 * PI * radius.powi(3);
        let max_angle = (radius / distance).asin();
        let energy = integrate(200_000, 0.0, max_angle, |direction| {
            let miss = distance * direction.sin();
            let chord = 2.0 * (radius * radius - miss * miss).max(0.0).sqrt();
            2.0 * PI * direction.sin() * chord / volume
        });
        let bias = energy * distance * distance - 1.0;
        assert!((0.0..1.0e-3).contains(&bias), "d={distance}: bias {bias}");
    }
}

#[test]
fn half_period_two_tap_ir_cancels_a_sine() {
    let period = 32;
    let half_period = period / 2;
    let input = (0..256)
        .map(|index| (std::f32::consts::TAU * index as f32 / period as f32).sin())
        .collect::<Vec<_>>();
    let mut output = vec![0.0; input.len() + half_period];
    for (index, sample) in input.iter().copied().enumerate() {
        output[index] += sample;
        output[index + half_period] += sample;
    }
    let steady_peak = output[half_period..input.len()]
        .iter()
        .fold(0.0_f32, |peak, value| peak.max(value.abs()));
    assert!(steady_peak < 1.0e-5);
}

#[test]
fn centered_binaural_arrivals_have_equal_levels_and_no_itd() {
    let right = Vec3::X;
    for direction in [-Vec3::Z, Vec3::Z, Vec3::Y, Vec3::ZERO] {
        let lateral = direction.normalize_or_zero().dot(right);
        let (offsets, gains) = analytic_binaural_estimate(lateral, 0.0875, 12.0, 48_000);
        assert_eq!(offsets, [0.0, 0.0]);
        assert!((gains[0] - gains[1]).abs() < 1.0e-7);
    }
}

#[test]
fn left_and_right_binaural_arrivals_are_mirrored() {
    let (left_offsets, left_gains) = analytic_binaural_estimate(-0.75, 0.0875, 12.0, 48_000);
    let (right_offsets, right_gains) = analytic_binaural_estimate(0.75, 0.0875, 12.0, 48_000);
    assert_eq!(left_offsets, [right_offsets[1], right_offsets[0]]);
    assert_eq!(left_gains, [right_gains[1], right_gains[0]]);
}

#[test]
fn maximum_binaural_itd_matches_spherical_head_formula() {
    let radius = 0.0875;
    let sample_rate = 48_000;
    let (offsets, _) = analytic_binaural_estimate(1.0, radius, 12.0, sample_rate);
    let expected = radius / SPEED_OF_SOUND_METERS_PER_SECOND
        * (std::f32::consts::FRAC_PI_2 + 1.0)
        * sample_rate as f32;
    assert!(((offsets[0] - offsets[1]) - expected).abs() < 1.0e-5);
}

#[test]
fn binaural_ild_gains_preserve_unit_energy() {
    for lateral in [-1.0, -0.5, 0.0, 0.5, 1.0] {
        let (_, gains) = analytic_binaural_estimate(lateral, 0.0875, 12.0, 48_000);
        assert!((gains[0] * gains[0] + gains[1] * gains[1] - 1.0).abs() < 1.0e-6);
    }
}
