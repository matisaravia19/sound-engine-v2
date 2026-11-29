//! Independent CPU calculations of acoustic estimator properties.
//!
//! These checks cover the UBD deflection density, the Fresnel windows of
//! mirror reflections and diffraction cones, and head-model formulas. Actual GPU transport is exercised by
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
            assert!(
                (sampled - eps).abs() < 1.0e-3,
                "k={k}, eps={eps}: {sampled}"
            );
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

/// Error function as the shaders approximate it; mirrors `erfApprox`.
fn erf_approx(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let value = 1.0 - poly * (-x * x).exp();
    if x < 0.0 {
        -value
    } else {
        value
    }
}

/// Cone window density in z; mirrors `coneDensity`.
fn cone_density(z: f64, center: f64, width: f64) -> f64 {
    let scale = PI.sqrt() / width;
    let mass = 0.5 * (erf_approx((1.0 - center) * scale) - erf_approx((-1.0 - center) * scale));
    let offset = (z - center) / width;
    (-PI * offset * offset).exp() / (width * mass)
}

#[test]
fn diffraction_cone_window_is_normalized_on_the_valid_axial_range() {
    // The window conserves energy for any centre and width, including low
    // frequencies whose width exceeds the whole range of z.
    for center in [-0.95, -0.3, 0.0, 0.6, 0.99] {
        for width in [1.0e-3, 0.05, 0.5, 2.0, 10.0] {
            let total = integrate(400_000, -1.0, 1.0, |z| cone_density(z, center, width));
            assert!(
                (total - 1.0).abs() < 1.0e-5,
                "center {center} width {width}: {total}"
            );
        }
    }
}

/// Specular weight of a hit at `hit` on the plane z = 0 for a path from
/// `origin`, over the image energy; mirrors `specularWeights`.
fn specular_weight(origin: [f64; 3], source: [f64; 3], hit: [f64; 3], wavelength: f64) -> f64 {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let norm = |a: [f64; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let incoming = sub(hit, origin);
    let spreading = norm(incoming);
    let cos_in = origin[2] / spreading;
    let image = [source[0], source[1], -source[2]];
    let unfolded = sub(image, origin);
    let total = norm(unfolded);
    let fraction = origin[2] / (origin[2] + source[2]);
    let mirror = [
        origin[0] + unfolded[0] * fraction,
        origin[1] + unfolded[1] * fraction,
        0.0,
    ];
    let cos_mirror = (origin[2] + source[2]) / total;
    let offset = sub(hit, mirror);
    let axis_length = unfolded[0].hypot(unfolded[1]);
    let along = if axis_length > 0.0 {
        (offset[0] * unfolded[0] + offset[1] * unfolded[1]) / axis_length
    } else {
        0.0
    };
    let offset_squared = (offset[0] * offset[0] + offset[1] * offset[1] - along * along)
        + along * along * cos_mirror * cos_mirror;
    let zone = wavelength * (total * fraction) * (total * (1.0 - fraction)) / total;
    let window = cos_mirror * (-PI * offset_squared / zone).exp() / zone;
    window * spreading * spreading / cos_in / (total * total)
}

#[test]
fn fresnel_window_returns_the_image_energy_over_an_infinite_plane() {
    // Summing the specular weight over every listener direction that hits the
    // plane, with the solid-angle measure cos / d^2 dA, gives exactly the
    // image-source energy 1 / D^2, at grazing and normal incidence and for
    // wavelengths from much smaller to larger than the geometry.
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
            let mut energy = 0.0;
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
                    energy += solid_angle * specular_weight(origin, source, hit, wavelength);
                }
            }
            let ratio = energy * total * total;
            assert!(
                (ratio - 1.0).abs() < 2.0e-3,
                "{origin:?} {source:?} lambda {wavelength}: {ratio}"
            );
        }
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
