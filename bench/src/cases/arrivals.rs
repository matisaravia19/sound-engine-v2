//! Geometric acoustics checked arrival by arrival and band by band against
//! image sources: direct sound, mirror reflections off one or several planes
//! at any angle, transmission through closed objects, rough surfaces, air
//! absorption, and their combinations.
//!
//! Each case reads the tracer's band amplitudes before synthesis
//! ([`sound_engine::acoustics::AcousticPipeline::trace_bands`]), groups the
//! exact arrivals whose sample windows overlap, and compares the complex
//! pressure in each group's window with the exact sum. A band is checked
//! only where the image solution holds, at least `FRESNEL_MARGIN` Fresnel
//! radii from every surface edge (see [`crate::reference::geometric`]);
//! other bands are reported.
//!
//! Known limitation: a factor that depends on the angle (reflection or
//! transmission) is applied at every bounce but the last at the traced ray's
//! own angle, while the last bounce's Fresnel zone accepts rays far from the
//! exact path at low frequencies. A multi-bounce or through-wall arrival then
//! takes that factor averaged over a spread of angles instead of at the
//! image path's angle. Cases where this shows set `angle_limited_below_hz`:
//! their lower bands are reported, not checked.

use crate::case::{Case, CaseScene, Context, Measurement, Settings, Trace};
use crate::reference::geometric::{Frame, Images, Layout, Surface, band_center_hz};
use crate::reference::{Complex, SPEED_OF_SOUND};
use glam::{DQuat, DVec3};
use sound_engine::acoustics::BandResponse;
use sound_engine::core::config::AirConditions;
use sound_engine::core::error::SoundResult;
use sound_engine::scene::Complex as EngineComplex;
use std::ops::RangeInclusive;

/// Response length in seconds, long enough for a 200 m path.
const SECONDS: f64 = 0.69;
/// Samples on each side of an arrival's own sample that count toward it.
const WINDOW: usize = 2;
/// Fresnel radii a crossing must keep from every quad edge for the band to
/// be checked.
const FRESNEL_MARGIN: f64 = 2.0;
/// Largest relative complex error of an arrival, and largest stray pressure
/// relative to all exact arrivals, for a typical case.
const TOLERANCE: f64 = 0.03;
const STRAY: f64 = 0.02;
/// Where diffuse sound arrives too, samples on each side of an arrival's
/// window whose energy measures the diffuse sound around it, and how many
/// times its typical pressure over the window an arrival may be off by
/// before its own error counts.
const NOISE_RING: usize = 8;
const NOISE_SPREAD: f64 = 3.0;
/// The same for paths that cross no surface: only rounding remains.
const EXACT_TOLERANCE: f64 = 1.0e-4;
const EXACT_STRAY: f64 = 1.0e-6;
/// Arrival error for long paths and the right-angle wedge, whose lowest
/// bands come out up to 6.5% off: the tracer's current accuracy there.
/// Tighten it as the model improves.
const LOW_BAND_TOLERANCE: f64 = 0.07;

pub(super) fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    cases.extend(free_field());
    cases.extend(one_mirror());
    cases.extend(wedges());
    cases.extend(parallel_planes());
    cases.push(shoebox());
    cases.extend(panels());
    cases.extend(transmissive_wall());
    cases.extend(rough_surfaces());
    cases.push(air());
    cases
}

/// One case: a scene, both ends, and what the comparison demands.
#[derive(Clone)]
struct ArrivalCase {
    name: String,
    layout: Layout,
    source: DVec3,
    listener: DVec3,
    bounces: u32,
    /// Largest relative complex error of an arrival in a checked band.
    tolerance: f64,
    /// Largest pressure, relative to all exact arrivals, outside every
    /// arrival's window in a checked band; `None` skips the check (diffuse
    /// sound arrives everywhere) and lets each arrival be off by the
    /// diffuse sound expected in its window.
    stray: Option<f64>,
    air: Option<AirConditions>,
    /// Bands centred below this frequency are reported instead of checked:
    /// there the earlier bounces' angle-dependent factors are averaged over
    /// a wide spread of angles (see the module documentation).
    angle_limited_below_hz: f64,
}

impl ArrivalCase {
    fn new(
        name: impl Into<String>,
        layout: &Layout,
        source: DVec3,
        listener: DVec3,
        bounces: u32,
    ) -> Self {
        Self {
            name: name.into(),
            layout: layout.clone(),
            source,
            listener,
            bounces,
            tolerance: TOLERANCE,
            stray: Some(STRAY),
            air: None,
            angle_limited_below_hz: 0.0,
        }
    }

    fn angle_limited_below(mut self, frequency_hz: f64) -> Self {
        self.angle_limited_below_hz = frequency_hz;
        self
    }

    fn tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    fn exact(mut self) -> Self {
        self.tolerance = EXACT_TOLERANCE;
        self.stray = Some(EXACT_STRAY);
        self
    }

    /// The same case with source and listener swapped.
    fn swapped(&self) -> Self {
        Self {
            name: format!("{}-swapped", self.name),
            source: self.listener,
            listener: self.source,
            ..self.clone()
        }
    }

    /// The case and its swapped twin.
    fn both_ways(self) -> [Case; 2] {
        [self.swapped().into_case(), self.into_case()]
    }

    fn into_case(self) -> Case {
        let mut trace = Trace::new(self.layout.description(), self.bounces, SECONDS);
        trace.air = self.air;
        Case {
            name: self.name.clone(),
            group: "arrivals",
            seeded: true,
            scene: Some(CaseScene::new(
                &trace,
                vec![(self.source.as_vec3(), self.listener.as_vec3())],
            )),
            run: Box::new(move |context| self.run(context, &trace)),
        }
    }

    fn run(&self, context: &Context, trace: &Trace) -> SoundResult<Vec<Measurement>> {
        let traced = context.trace_bands(trace, self.source.as_vec3(), self.listener.as_vec3())?;
        let band_count = traced.band_count();
        let bounces = context.settings.bounces.unwrap_or(self.bounces);
        let mut images = self.layout.images(
            self.source,
            self.listener,
            bounces,
            SPEED_OF_SOUND * SECONDS - 1.0,
            band_count,
        );
        if let Some(air) = self.air {
            for image in &mut images.arrivals {
                for (band, value) in image.amplitude.iter_mut().enumerate() {
                    let m = f64::from(
                        air.energy_absorption_at(band_center_hz(band, band_count) as f32),
                    );
                    *value = *value * (-0.5 * m * image.length).exp();
                }
            }
        }
        Ok(compare(
            &traced,
            &images,
            context.settings.sample_rate,
            self.tolerance,
            self.stray,
            self.angle_limited_below_hz,
        ))
    }
}

/// Arrivals whose windows overlap, compared as one.
struct Cluster {
    first: usize,
    last: usize,
    expected: Vec<Complex>,
    /// Sum of the arrivals' magnitudes per band, the scale errors are
    /// measured against: arrivals that cancel (a direct sound and its
    /// inverted grazing reflection) leave a sum too small to divide by.
    scale: Vec<f64>,
}

/// Exact arrivals grouped where their windows overlap, with each group's
/// window of samples.
fn clusters(
    images: &Images,
    sample_rate: u32,
    samples: usize,
) -> (Vec<Cluster>, Vec<RangeInclusive<usize>>) {
    let mut arrivals: Vec<_> = images.arrivals.iter().collect();
    arrivals.sort_by(|a, b| a.length.total_cmp(&b.length));
    let mut clusters: Vec<Cluster> = Vec::new();
    for arrival in arrivals {
        let sample = (arrival.length / SPEED_OF_SOUND * f64::from(sample_rate)).round() as usize;
        match clusters.last_mut() {
            Some(cluster) if sample <= cluster.last + 2 * WINDOW => {
                cluster.last = sample;
                for (sum, value) in cluster.expected.iter_mut().zip(&arrival.amplitude) {
                    *sum += *value;
                }
                for (scale, value) in cluster.scale.iter_mut().zip(&arrival.amplitude) {
                    *scale += value.abs();
                }
            }
            _ => clusters.push(Cluster {
                first: sample,
                last: sample,
                expected: arrival.amplitude.clone(),
                scale: arrival.amplitude.iter().map(|value| value.abs()).collect(),
            }),
        }
    }
    let windows = clusters
        .iter()
        .map(|cluster| {
            cluster.first.saturating_sub(WINDOW)..=(cluster.last + WINDOW).min(samples - 1)
        })
        .collect();
    (clusters, windows)
}

/// Whether each sample lies in the window of an exact arrival.
pub(super) fn in_arrival_windows(images: &Images, sample_rate: u32, samples: usize) -> Vec<bool> {
    let mut inside = vec![false; samples];
    for window in clusters(images, sample_rate, samples).1 {
        inside[window].fill(true);
    }
    inside
}

/// Worst arrival error and stray pressure per band, checked where the
/// Fresnel margin allows and the band is centred at or above
/// `angle_limited_below_hz`, and reported elsewhere. Without a stray limit the
/// scene scatters, and an arrival's error counts only beyond
/// `NOISE_SPREAD` times the diffuse pressure expected in its window.
pub(super) fn compare(
    traced: &BandResponse,
    images: &Images,
    sample_rate: u32,
    tolerance: f64,
    stray_limit: Option<f64>,
    angle_limited_below_hz: f64,
) -> Vec<Measurement> {
    let band_count = traced.band_count();
    let samples = traced.sample_count();
    let at = |sample: usize, band: usize| {
        let (re, im) = traced.amplitude(sample, 0, band);
        Complex {
            re: f64::from(re),
            im: f64::from(im),
        }
    };
    let (clusters, windows) = clusters(images, sample_rate, samples);
    let in_window = in_arrival_windows(images, sample_rate, samples);
    let mut measurements = Vec::new();
    for band in 0..band_count {
        let center = band_center_hz(band, band_count);
        let label = format!("{center:.0} Hz");
        let near_edge = images.margin[band] < FRESNEL_MARGIN;
        let angle_limited = center < angle_limited_below_hz;
        let checked = !near_edge && !angle_limited;
        let error = clusters
            .iter()
            .zip(&windows)
            .map(|(cluster, window)| {
                let sum = window
                    .clone()
                    .fold(Complex::ZERO, |sum, sample| sum + at(sample, band));
                let expected = cluster.expected[band];
                // Diffuse sound, with its random signs, adds its own pressure
                // to the window. Its typical size follows from the energy per
                // sample beside the window (the larger side, since a surface
                // scatters only from its mirror path's length on).
                let noise = if stray_limit.is_none() {
                    let density = |range: std::ops::Range<usize>| {
                        let outside: Vec<usize> =
                            range.filter(|&s| s < samples && !in_window[s]).collect();
                        let energy: f64 = outside.iter().map(|&s| at(s, band).abs().powi(2)).sum();
                        energy / outside.len().max(1) as f64
                    };
                    let (first, last) = (*window.start(), *window.end());
                    let beside = density(first.saturating_sub(NOISE_RING)..first)
                        .max(density(last + 1..last + 1 + NOISE_RING));
                    NOISE_SPREAD * (beside * (last - first + 1) as f64).sqrt()
                } else {
                    0.0
                };
                ((sum - expected).abs() - noise).max(0.0) / cluster.scale[band].max(1.0e-12)
            })
            .fold(0.0, f64::max);
        let exact_total: f64 = images
            .arrivals
            .iter()
            .map(|image| image.amplitude[band].abs())
            .sum();
        let stray = (0..samples)
            .filter(|&s| !in_window[s])
            .map(|s| at(s, band).abs())
            .sum::<f64>()
            / exact_total.max(1.0e-12);
        if checked {
            measurements.push(Measurement::at_most(
                format!("arrival error {label}"),
                "",
                error,
                tolerance,
            ));
            measurements.push(match stray_limit {
                Some(limit) => {
                    Measurement::at_most(format!("stray pressure {label}"), "", stray, limit)
                }
                None => Measurement::report(format!("stray pressure {label}"), "", stray),
            });
        } else {
            let reason = if near_edge {
                "near an edge"
            } else {
                "angle-averaged at low frequency"
            };
            measurements.push(Measurement::report(
                format!("arrival error {label} ({reason})"),
                "",
                error,
            ));
        }
    }
    measurements
}

/// An opaque surface whose admittance, and so its absorption and phase,
/// changes from band to band: stiff and springy, then massy, then lossy.
pub(super) fn banded_mirror() -> Surface {
    Surface::opaque([
        EngineComplex::new(0.0, 0.0),
        EngineComplex::new(0.02, 0.4),
        EngineComplex::new(0.05, -0.3),
        EngineComplex::new(0.1, 0.15),
        EngineComplex::new(0.2, -0.6),
        EngineComplex::new(0.3, 0.0),
        EngineComplex::new(0.5, 0.5),
        EngineComplex::new(0.8, -0.2),
    ])
}

/// A second opaque surface, different in every band.
fn other_mirror() -> Surface {
    Surface::opaque([
        EngineComplex::new(0.3, -0.8),
        EngineComplex::new(0.15, 0.2),
        EngineComplex::new(0.1, -0.1),
        EngineComplex::new(0.05, 0.05),
        EngineComplex::new(0.02, -0.4),
        EngineComplex::new(0.01, 0.3),
        EngineComplex::new(0.005, -0.1),
        EngineComplex::new(0.0, 0.0),
    ])
}

fn polar_point(radius: f64, angle: f64, height: f64) -> DVec3 {
    DVec3::new(radius * angle.cos(), radius * angle.sin(), height)
}

/// Picks the source and listener, one from each list and at least a metre
/// apart, whose candidate paths keep farthest from every quad edge at
/// 250 Hz, so that the exact image solution holds in as many bands as
/// possible.
fn clearest_ends(layout: &Layout, points: &[DVec3], bounces: u32) -> (DVec3, DVec3) {
    let mut best = (f64::NEG_INFINITY, points[0], points[0]);
    for &source in points {
        for &listener in points {
            if source.distance(listener) < 1.0 {
                continue;
            }
            let margin = layout
                .images(source, listener, bounces, SPEED_OF_SOUND * SECONDS, 8)
                .margin[2];
            if margin > best.0 {
                best = (margin, source, listener);
            }
        }
    }
    (best.1, best.2)
}

/// Free field: one arrival, `1 / d` in every band at the sample of `d`, and
/// nothing else, from 5 cm to 200 m.
fn free_field() -> Vec<Case> {
    let listener = DVec3::new(0.3, -1.2, 0.7);
    [
        (0.05, DVec3::new(1.0, 0.0, 0.0)),
        (0.37, DVec3::new(-0.3, 0.8, 0.5)),
        (2.0, DVec3::new(0.0, 0.0, -1.0)),
        (19.3, DVec3::new(0.577, -0.577, 0.577)),
        (97.0, DVec3::new(-0.9, -0.1, 0.42)),
        (200.0, DVec3::new(0.2, 0.97, -0.1)),
    ]
    .into_iter()
    .map(|(distance, direction)| {
        let source = listener + direction.normalize() * distance;
        ArrivalCase::new(
            format!("free-field-{distance}m"),
            &Layout::default(),
            source,
            listener,
            2,
        )
        .exact()
        .into_case()
    })
    .collect()
}

/// One large tilted plane: the image arrives with `sqrt(1 - a)` at the
/// reflection phase, at normal and grazing incidence, with either end a
/// couple of centimetres from the plane, both ways round, in any number of
/// traced bands, and with few rays: the mirror lobes are never narrower than
/// one ray.
fn one_mirror() -> Vec<Case> {
    let frame = Frame::plane(DVec3::new(0.3, -0.2, 0.1), DVec3::new(0.2, -0.35, 1.0));
    let mut layout = Layout::default();
    let surface = layout.surface(banded_mirror());
    layout.plane(frame, 0.0, 150.0, surface);
    let mut cases = Vec::new();
    for (name, source, listener) in [
        ("normal", (0.0, 0.0, 2.0), (0.0, 0.0, 0.7)),
        ("oblique", (-1.0, 0.5, 1.5), (3.0, -0.2, 0.9)),
        ("grazing", (-15.0, 0.0, 0.3), (15.0, 0.5, 0.25)),
        ("listener-2cm", (1.0, 2.0, 3.0), (0.0, 0.0, 0.02)),
        ("source-2cm", (0.0, 0.0, 0.02), (2.0, 1.0, 1.5)),
        ("far-apart", (-40.0, 10.0, 5.0), (40.0, -5.0, 8.0)),
    ] {
        let at = |(x, y, z)| frame.at(x, y, z);
        let case = ArrivalCase::new(
            format!("mirror-{name}"),
            &layout,
            at(source),
            at(listener),
            1,
        );
        let tolerance = if name == "far-apart" {
            LOW_BAND_TOLERANCE
        } else {
            TOLERANCE
        };
        cases.extend(case.tolerance(tolerance).both_ways());
    }
    let oblique = ArrivalCase::new(
        "",
        &layout,
        frame.at(-1.0, 0.5, 1.5),
        frame.at(3.0, -0.2, 0.9),
        1,
    );
    cases.push(with_settings("mirror-3-bands", oblique.clone(), |s| {
        s.bands = 3
    }));
    cases.push(with_settings("mirror-65536-rays", oblique, |s| {
        s.rays = 65_536
    }));
    cases
}

/// Two planes meeting along a line, opened from 30 to 135 degrees, each of
/// its own material: every image up to fourth order that is valid arrives
/// with the product of its walls' factors, and no other.
fn wedges() -> Vec<Case> {
    let mut cases = Vec::new();
    for degrees in [30.0_f64, 50.0, 60.0, 90.0, 135.0] {
        let opening = degrees.to_radians();
        let mut layout = Layout::default();
        let first = layout.surface(banded_mirror());
        let second = layout.surface(other_mirror());
        let foot = DVec3::new(0.0, 0.0, -60.0);
        layout.quad(
            Frame::IDENTITY,
            foot,
            polar_point(60.0, 0.0, 0.0),
            DVec3::Z * 120.0,
            first,
        );
        layout.quad(
            Frame::IDENTITY,
            foot,
            polar_point(60.0, opening, 0.0),
            DVec3::Z * 120.0,
            second,
        );
        let mut inside = Vec::new();
        for radius in [1.5, 2.5, 3.5, 4.5, 5.5] {
            for share in [0.15, 0.3, 0.45, 0.6, 0.75, 0.9] {
                for height in [-1.0, 0.0, 1.0] {
                    inside.push(polar_point(radius, share * opening, height));
                }
            }
        }
        let (source, listener) = clearest_ends(&layout, &inside, 4);
        let case = ArrivalCase::new(format!("wedge-{degrees}deg"), &layout, source, listener, 4);
        let tolerance = if degrees == 90.0 {
            LOW_BAND_TOLERANCE
        } else {
            TOLERANCE
        };
        cases.extend(case.tolerance(tolerance).both_ways());
    }
    cases
}

/// A tilted floor and ceiling of different materials: images up to sixth
/// order, each with the factors of the walls it alternates between.
fn parallel_planes() -> [Case; 2] {
    let frame = Frame::plane(DVec3::new(-0.4, 0.2, 0.0), DVec3::new(-0.1, 0.25, 1.0));
    let mut layout = Layout::default();
    let floor = layout.surface(banded_mirror());
    let ceiling = layout.surface(other_mirror());
    layout.plane(frame, 0.0, 150.0, floor);
    layout.plane(frame, 3.1, 150.0, ceiling);
    ArrivalCase::new(
        "floor-ceiling",
        &layout,
        frame.at(0.0, 0.0, 1.0),
        frame.at(2.3, 0.7, 2.2),
        6,
    )
    .angle_limited_below(100.0)
    .both_ways()
}

/// A rotated rectangular hall with a different floor: every image is valid
/// in a box and arrives with its walls' factors. The more images, the surer
/// one of them passes near an edge in Fresnel terms, so the hall is large
/// and stops at second order.
fn shoebox() -> Case {
    let frame = Frame {
        origin: DVec3::new(2.0, -1.0, 0.5),
        rotation: DQuat::from_axis_angle(DVec3::new(0.3, 1.0, 0.2).normalize(), 0.7),
    };
    let mut layout = Layout::default();
    let walls = layout.surface(other_mirror());
    let floor = layout.surface(banded_mirror());
    let size = DVec3::new(37.0, 23.0, 13.0);
    layout.cuboid(frame, DVec3::ZERO, size, walls, false);
    // The low z face is the floor.
    let floor_face = layout
        .quads
        .iter()
        .position(|quad| {
            (quad.corner - frame.origin).length() < 1.0e-9
                && quad.normal().dot(frame.direction(DVec3::Z)) < -0.99
        })
        .expect("floor face");
    layout.quads[floor_face].surface = floor;
    let inside = grid(frame, DVec3::splat(0.5), size - DVec3::splat(0.5), 4);
    let (source, listener) = clearest_ends(&layout, &inside, 2);
    ArrivalCase::new("shoebox", &layout, source, listener, 2).into_case()
}

/// Points of the local box between `min` and `max`, one in each cell of an
/// `n` per side grid, strictly inside it. Each point is shifted within its
/// cell by the other indices, so no two points share a coordinate and no
/// source and listener sit symmetrically about a wall's edge.
fn grid(frame: Frame, min: DVec3, max: DVec3, n: usize) -> Vec<DVec3> {
    let shift = |a: usize, b: usize| 0.2 + 0.6 * (0.618 * a as f64 + 0.382 * b as f64).fract();
    let step = |i: usize, a: usize, b: usize| (i as f64 + shift(a, b)) / n as f64;
    let mut points = Vec::new();
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let local =
                    min + (max - min) * DVec3::new(step(i, j, k), step(j, k, i), step(k, i, j));
                points.push(frame.at(local.x, local.y, local.z));
            }
        }
    }
    points
}

/// Closed panels crossed at steep angles, of different thickness and
/// material: the direct sound takes each one's factor once.
fn panels() -> Vec<Case> {
    // A lossy mass with a slightly absorbing face, and a nearly lossless,
    // springier panel.
    let first = Surface::panel(
        [EngineComplex::new(0.05, 0.0); 8],
        [
            EngineComplex::new(0.6, -4.0),
            EngineComplex::new(0.5, -2.0),
            EngineComplex::new(0.4, -1.0),
            EngineComplex::new(0.3, -0.5),
            EngineComplex::new(0.2, -0.25),
            EngineComplex::new(0.1, -0.12),
            EngineComplex::new(0.05, -0.06),
            EngineComplex::new(0.02, -0.03),
        ],
    );
    let second = Surface::panel(
        [EngineComplex::new(0.0, 0.0); 8],
        [
            EngineComplex::new(0.02, 6.0),
            EngineComplex::new(0.02, 3.0),
            EngineComplex::new(0.02, -1.5),
            EngineComplex::new(0.02, -0.8),
            EngineComplex::new(0.01, -0.5),
            EngineComplex::new(0.01, -0.3),
            EngineComplex::new(0.01, -0.2),
            EngineComplex::new(0.01, -0.1),
        ],
    );
    let (source, listener) = (DVec3::new(-3.0, 0.2, 0.1), DVec3::new(3.0, -0.3, 0.4));
    let mut cases = Vec::new();
    for (name, slabs) in [
        ("thin-70deg", vec![(0.0, 0.1, 70.0, 0)]),
        ("thick-80deg", vec![(0.0, 1.5, 80.0, 1)]),
        ("source-5cm", vec![(-2.9, 0.1, 0.0, 0)]),
        (
            "three-mixed",
            vec![
                (-1.5, 0.2, 30.0, 0),
                (0.0, 0.05, -60.0, 1),
                (1.6, 0.6, 75.0, 0),
            ],
        ),
    ] {
        let mut layout = Layout::default();
        let surfaces = [layout.surface(first), layout.surface(second)];
        for (center, thickness, degrees, surface) in slabs {
            let frame = Frame {
                origin: DVec3::new(center, 0.0, 0.0),
                rotation: DQuat::from_rotation_z(f64::to_radians(degrees)),
            };
            let half = thickness / 2.0;
            let (min, max) = (
                DVec3::new(-half, -20.0, -20.0),
                DVec3::new(half, 20.0, 20.0),
            );
            layout.cuboid(frame, min, max, surfaces[surface], true);
        }
        cases.extend(
            ArrivalCase::new(format!("panel-{name}"), &layout, source, listener, 0)
                .exact()
                .both_ways(),
        );
    }
    cases
}

/// A wall that reflects part of the sound, lets part through and absorbs
/// the rest, in front of a mirror: reflections off both of its faces,
/// reflections behind it reached through it once or twice, and the direct
/// sound through it, each with its own factors. Paths pick reflection or
/// transmission at random at the wall, so every seed must hold.
fn transmissive_wall() -> Vec<Case> {
    let wall = Surface::panel(
        [
            EngineComplex::new(0.3, 0.1),
            EngineComplex::new(0.35, 0.0),
            EngineComplex::new(0.4, -0.1),
            EngineComplex::new(0.45, -0.2),
            EngineComplex::new(0.5, -0.2),
            EngineComplex::new(0.55, -0.1),
            EngineComplex::new(0.6, 0.0),
            EngineComplex::new(0.7, 0.1),
        ],
        [
            EngineComplex::new(1.5, -3.0),
            EngineComplex::new(1.3, -2.2),
            EngineComplex::new(1.1, -1.6),
            EngineComplex::new(1.0, -1.2),
            EngineComplex::new(0.9, -0.9),
            EngineComplex::new(0.8, -0.7),
            EngineComplex::new(0.75, -0.5),
            EngineComplex::new(0.7, -0.3),
        ],
    );
    let rotated = Frame {
        origin: DVec3::new(0.5, 1.0, -0.3),
        rotation: DQuat::from_axis_angle(DVec3::new(1.0, 0.4, -0.6).normalize(), 1.1),
    };
    let mut cases = Vec::new();
    for (name, frame) in [("upright", Frame::IDENTITY), ("rotated", rotated)] {
        let mut layout = Layout::default();
        let wall = layout.surface(wall);
        let mirror = layout.surface(banded_mirror());
        layout.cuboid(
            frame,
            DVec3::new(0.0, -15.0, -15.0),
            DVec3::new(0.2, 15.0, 15.0),
            wall,
            true,
        );
        layout.quad(
            frame,
            DVec3::new(2.5, -40.0, -40.0),
            DVec3::Z * 80.0,
            DVec3::Y * 80.0,
            mirror,
        );
        let (front, behind) = (frame.at(-1.5, 0.4, 0.2), frame.at(-3.0, -0.5, -0.3));
        cases.push(
            ArrivalCase::new(format!("wall-{name}-front"), &layout, front, behind, 4)
                .angle_limited_below(200.0)
                .into_case(),
        );
        let (between, front) = (frame.at(1.2, 0.3, -0.2), frame.at(-2.0, -0.4, 0.5));
        cases.extend(
            ArrivalCase::new(format!("wall-{name}-through"), &layout, between, front, 4)
                .angle_limited_below(700.0)
                .both_ways(),
        );
    }
    cases
}

/// Rough surfaces keep the mirror share of every reflection,
/// `sqrt(1 - s) R`. Paths past a rough wall pick mirror or scattered
/// at random, so every seed must hold. The scattered part has random signs,
/// so it only adds noise around the arrivals and the stray check is off.
fn rough_surfaces() -> Vec<Case> {
    let frame = Frame::plane(DVec3::ZERO, DVec3::new(0.3, 0.1, 1.0));
    let mut layout = Layout::default();
    let mut rough = banded_mirror();
    rough.scattering = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.2, 0.05];
    let surface = layout.surface(rough);
    layout.plane(frame, 0.0, 150.0, surface);
    let mut plane = ArrivalCase::new(
        "rough-plane",
        &layout,
        frame.at(-1.0, 0.5, 1.5),
        frame.at(3.0, -0.2, 0.9),
        1,
    );
    plane.tolerance = 0.05;
    plane.stray = None;

    let frame = Frame::plane(DVec3::new(-0.4, 0.2, 0.0), DVec3::new(-0.1, 0.25, 1.0));
    let mut layout = Layout::default();
    let mut floor = banded_mirror();
    floor.scattering = [0.1, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4];
    let mut ceiling = other_mirror();
    ceiling.scattering = [0.05, 0.1, 0.1, 0.15, 0.2, 0.2, 0.25, 0.3];
    let (floor, ceiling) = (layout.surface(floor), layout.surface(ceiling));
    layout.plane(frame, 0.0, 150.0, floor);
    layout.plane(frame, 3.1, 150.0, ceiling);
    let mut room = ArrivalCase::new(
        "rough-floor-ceiling",
        &layout,
        frame.at(0.0, 0.0, 1.0),
        frame.at(2.3, 0.7, 2.2),
        3,
    );
    room.stray = None;

    let mut cases = Vec::from(plane.both_ways());
    cases.push(room.into_case());
    cases
}

/// Direct sound and a mirror reflection over 45 m and more: each loses
/// `exp(-m L / 2)` of its pressure over its own length `L`, band by band.
fn air() -> Case {
    let mut layout = Layout::default();
    let surface = layout.surface(Surface::rigid());
    layout.plane(Frame::IDENTITY, 0.0, 150.0, surface);
    let mut case = ArrivalCase::new(
        "air",
        &layout,
        DVec3::new(-20.0, 3.0, 6.0),
        DVec3::new(25.0, -4.0, 4.0),
        1,
    );
    case.air = Some(AirConditions::STANDARD);
    case.tolerance(LOW_BAND_TOLERANCE).into_case()
}

/// `case` run with its settings changed by `change`.
fn with_settings(name: &str, case: ArrivalCase, change: fn(&mut Settings)) -> Case {
    let mut inner = ArrivalCase {
        name: name.into(),
        ..case
    }
    .into_case();
    Case {
        name: inner.name.clone(),
        group: inner.group,
        seeded: true,
        scene: inner.scene.take(),
        run: Box::new(move |context| {
            let mut settings = context.settings.clone();
            change(&mut settings);
            (inner.run)(&Context::new(context.gpu, &settings, context.seed))
        }),
    }
}
