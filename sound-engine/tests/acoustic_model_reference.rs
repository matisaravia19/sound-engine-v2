//! Independent CPU calculations of acoustic estimator properties.
//!
//! These checks cover the Fresnel windows of mirror reflections, the edge
//! sources of diffraction, and head-model formulas. Actual GPU transport is
//! exercised by
//! `listener_backward_validation` and the hardware tests; the reference
//! calculations here never execute the shaders.

use glam::Vec3;
use std::f64::consts::PI;

const SPEED_OF_SOUND_METERS_PER_SECOND: f32 = 343.0;

fn integrate(steps: usize, low: f64, high: f64, f: impl Fn(f64) -> f64) -> f64 {
    let step = (high - low) / steps as f64;
    (0..steps)
        .map(|i| f(low + (i as f64 + 0.5) * step))
        .sum::<f64>()
        * step
}

fn analytic_head_model_estimate(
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

/// Error function, Abramowitz and Stegun 7.1.26; mirrors `erfApprox`.
fn erf_approx(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    x.signum() * (1.0 - poly * (-x * x).exp())
}

/// Specular weight of a hit at `hit` on the plane z = 0 for a path from
/// `origin` whose ray stands for `ray_solid_angle` steradians there, on the
/// path's amplitude; mirrors `specularWeights` and `planeShareOfLobe`.
fn specular_weight(
    origin: [f64; 3],
    source: [f64; 3],
    hit: [f64; 3],
    wavelength: f64,
    ray_solid_angle: f64,
) -> f64 {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let norm = |a: [f64; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let incoming = sub(hit, origin);
    let spreading = norm(incoming);
    let image = [source[0], source[1], -source[2]];
    let unfolded = sub(image, origin);
    let total = norm(unfolded);
    let to_mirror = total * origin[2] / (origin[2] + source[2]);
    let from_mirror = total - to_mirror;
    let cos_angle =
        (incoming[0] * unfolded[0] + incoming[1] * unfolded[1] + incoming[2] * unfolded[2])
            / (spreading * total);
    let cone = (wavelength * from_mirror / (to_mirror * total)).max(ray_solid_angle);
    let kappa = (2.0 * PI / cone).max(1.0e-3);
    let lobe =
        kappa * (-kappa * (1.0 - cos_angle)).exp() / (2.0 * PI * (1.0 - (-2.0 * kappa).exp()));
    let sin_elevation = (origin[2] + source[2]) / total;
    let width = (0.5 * kappa * (1.0 - (-kappa / 3.0).exp())).sqrt();
    let normal_share = 1.0 / (1.0 + (-kappa).exp());
    let share = 0.5 + (normal_share - 0.5) * erf_approx(sin_elevation * width) / erf_approx(width);
    lobe / (share * total)
}

#[test]
fn fresnel_window_returns_the_image_amplitude_over_an_infinite_plane() {
    // Summing the specular weight over every listener direction that hits the
    // plane, with the solid-angle measure cos / d^2 dA, gives the image-source
    // amplitude 1 / D, at grazing and normal incidence, for wavelengths from
    // much smaller to larger than the geometry, and whether the lobe is the
    // Fresnel cone or widened to a wide ray's own cone: exactly at normal
    // incidence, and within the 0.6% of the lobe's approximate share of
    // directions that reach the plane otherwise.
    for ray_solid_angle in [0.0, 0.05, 2.0] {
        for (origin, source) in [
            ([0.0, 0.0, 1.5], [0.0, 0.0, 1.5]),
            ([0.0, 0.0, 1.5], [4.0, 1.0, 1.2]),
            ([0.0, 0.0, 0.3], [12.0, -2.0, 0.4]),
        ] {
            let image: [f64; 3] = [source[0], source[1], -source[2]];
            let total = ((image[0] - origin[0]).powi(2)
                + (image[1] - origin[1]).powi(2)
                + (image[2] - origin[2]).powi(2))
            .sqrt();
            for wavelength in [0.04, 0.343, 5.5] {
                let extent = 400.0_f64;
                let steps = 1500;
                let mut amplitude = 0.0;
                // Polar grid about the mirror point, finer near it.
                let fraction = origin[2] / (origin[2] + source[2]);
                let center = [
                    origin[0] + (image[0] - origin[0]) * fraction,
                    origin[1] + (image[1] - origin[1]) * fraction,
                ];
                let radii: Vec<f64> = (0..=steps)
                    .map(|step| 1.0e-4 * (extent / 1.0e-4_f64).powf(step as f64 / steps as f64))
                    .collect();
                let angles = 720;
                for ring in radii.windows(2) {
                    let radius = 0.5 * (ring[0] + ring[1]);
                    for sector in 0..angles {
                        let angle = (sector as f64 + 0.5) / angles as f64 * 2.0 * PI;
                        let hit = [
                            center[0] + radius * angle.cos(),
                            center[1] + radius * angle.sin(),
                            0.0,
                        ];
                        let distance_squared = (hit[0] - origin[0]).powi(2)
                            + (hit[1] - origin[1]).powi(2)
                            + origin[2].powi(2);
                        let solid_angle = origin[2] / distance_squared.sqrt() / distance_squared
                            * radius
                            * (ring[1] - ring[0])
                            * 2.0
                            * PI
                            / angles as f64;
                        amplitude += solid_angle
                            * specular_weight(origin, source, hit, wavelength, ray_solid_angle);
                    }
                }
                let ratio = amplitude * total;
                let normal = origin[0] == source[0] && origin[1] == source[1];
                let tolerance = if normal {
                    2.0e-3
                } else {
                    8.0e-3
                };
                assert!(
                    (ratio - 1.0).abs() < tolerance,
                    "{origin:?} {source:?} lambda {wavelength} solid angle {ray_solid_angle}: {ratio}"
                );
            }
        }
    }
}

/// Edge-source pressure per meter of edge of a thin screen (open angle 2 PI)
/// between ends at radii `radius_a`, `radius_b` and angles `theta_a`,
/// `theta_b` around it, at axial offset `z` from both; mirrors
/// `edgeSourceWeight`.
fn screen_edge_source(radius_a: f64, theta_a: f64, radius_b: f64, theta_b: f64, z: f64) -> f64 {
    let nu = 0.5;
    let m = radius_a.hypot(z);
    let l = radius_b.hypot(z);
    let x = ((m * l + z * z) / (radius_a * radius_b)).max(1.0);
    let cosh_nu_eta = (nu * x.acosh()).cosh();
    let beta: f64 = [-1.0, 1.0]
        .iter()
        .flat_map(|s| [-1.0, 1.0].map(|t| nu * (PI + s * theta_a + t * theta_b)))
        .map(|phi| phi.sin() / (cosh_nu_eta - phi.cos()))
        .sum();
    -nu / (4.0 * PI) * beta / (m * l)
}

#[test]
fn edge_sources_make_up_half_the_cut_direct_sound_at_the_shadow_boundary() {
    // Just inside the shadow the edge's first arrivals add half the direct
    // sound; just outside they take half away. So the sound stays continuous
    // where the screen starts to block the direct path.
    let (radius_a, radius_b, theta_a) = (2.0_f64, 3.0_f64, 1.0_f64);
    let onset = radius_a + radius_b;
    let early = |theta_b: f64| {
        // Edge points whose path is at most 5 cm longer than the onset.
        let reach = ((onset + 0.05).powi(2) - onset.powi(2)).sqrt();
        integrate(400_000, -reach, reach, |z| {
            let path = radius_a.hypot(z) + radius_b.hypot(z);
            if path < onset + 0.05 {
                screen_edge_source(radius_a, theta_a, radius_b, theta_b, z)
            } else {
                0.0
            }
        }) * onset
    };
    let boundary = theta_a + PI;
    let shadowed = early(boundary + 0.02);
    let lit = early(boundary - 0.02);
    assert!((shadowed - 0.5).abs() < 0.06, "shadow side {shadowed}");
    assert!((lit + 0.5).abs() < 0.1, "lit side {lit}");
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
fn centered_stereo_arrivals_have_equal_levels_and_no_itd() {
    let right = Vec3::X;
    for direction in [-Vec3::Z, Vec3::Z, Vec3::Y, Vec3::ZERO] {
        let lateral = direction.normalize_or_zero().dot(right);
        let (offsets, gains) = analytic_head_model_estimate(lateral, 0.0875, 12.0, 48_000);
        assert_eq!(offsets, [0.0, 0.0]);
        assert!((gains[0] - gains[1]).abs() < 1.0e-7);
    }
}

#[test]
fn left_and_right_stereo_arrivals_are_mirrored() {
    let (left_offsets, left_gains) = analytic_head_model_estimate(-0.75, 0.0875, 12.0, 48_000);
    let (right_offsets, right_gains) = analytic_head_model_estimate(0.75, 0.0875, 12.0, 48_000);
    assert_eq!(left_offsets, [right_offsets[1], right_offsets[0]]);
    assert_eq!(left_gains, [right_gains[1], right_gains[0]]);
}

#[test]
fn maximum_head_model_itd_matches_spherical_head_formula() {
    let radius = 0.0875;
    let sample_rate = 48_000;
    let (offsets, _) = analytic_head_model_estimate(1.0, radius, 12.0, sample_rate);
    let expected = radius / SPEED_OF_SOUND_METERS_PER_SECOND
        * (std::f32::consts::FRAC_PI_2 + 1.0)
        * sample_rate as f32;
    assert!(((offsets[0] - offsets[1]) - expected).abs() < 1.0e-5);
}

#[test]
fn head_model_ild_gains_preserve_unit_energy() {
    for lateral in [-1.0, -0.5, 0.0, 0.5, 1.0] {
        let (_, gains) = analytic_head_model_estimate(lateral, 0.0875, 12.0, 48_000);
        assert!((gains[0] * gains[0] + gains[1] * gains[1] - 1.0).abs() < 1.0e-6);
    }
}
