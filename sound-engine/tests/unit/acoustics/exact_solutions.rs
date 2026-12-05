//! Hardware checks against exact image-source solutions, arrival by arrival
//! and band by band: direct sound, mirror reflections off one or several
//! planes at any angle, transmission through closed objects, and their
//! combinations.
//!
//! Without authored edges the tracer models geometric acoustics, whose exact
//! answer for flat surfaces is the image-source sum: every valid image arrives
//! at its own delay with 1 / D times the pressure factors of what it meets,
//! sqrt((1 - absorption)(1 - scattering)) at the reflection phase per
//! reflection and sqrt(transmission) at the transmission phase per object
//! entered. `reference` enumerates them with full validity and occlusion
//! checks.
//!
//! That answer is sharp at the edges of surfaces; real sound, and the tracer's
//! Fresnel-zone lobes, are not. Within a few Fresnel radii of an edge the two
//! differ by design, so a band is checked only when every candidate path,
//! valid or not, keeps its surface crossings at least `FRESNEL_MARGIN` radii
//! from every quad boundary. Other bands are printed, not checked.

use super::bands::{AMPLITUDE_IMAGINARY, AMPLITUDE_REAL, TracedBands};
use super::{AcousticPipeline, AcousticPipelineConfig, AcousticQuery};
use crate::core::config::*;
use crate::core::error::SoundResult;
use crate::core::units::SPEED_OF_SOUND_METERS_PER_SECOND;
use crate::gpu::backend::VkBackend;
use crate::scene::BAND_COUNT;
use crate::scene::{
    BAND_CENTERS_HZ, Material, MeshAsset, SceneDescription, SceneManager, SceneObject,
};
use crate::{ListenerPose, PointSource};
use glam::{DQuat, DVec3, Mat4, Vec3};
use std::ops::{Add, Mul, Sub};

const SAMPLE_RATE: u32 = 48_000;
const IR_SAMPLES: u32 = 32_768;
/// Samples on each side of an arrival's own sample that count toward it.
const WINDOW: usize = 2;
const RAYS: u32 = 1 << 20;
/// Fresnel radii a crossing must keep from every quad edge for the band to be
/// checked.
const FRESNEL_MARGIN: f64 = 2.0;

// -----------------------------------------------------------------------------
// Complex band amplitudes
// -----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    const ONE: Self = Self {
        re: 1.0,
        im: 0.0,
    };

    fn polar(magnitude: f64, phase: f64) -> Self {
        Self {
            re: magnitude * phase.cos(),
            im: magnitude * phase.sin(),
        }
    }

    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }
}

impl Add for Complex {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }
}

impl Sub for Complex {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }
}

impl Mul for Complex {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }
}

impl Mul<f64> for Complex {
    type Output = Self;
    fn mul(self, factor: f64) -> Self {
        Self {
            re: self.re * factor,
            im: self.im * factor,
        }
    }
}

type Bands = [Complex; BAND_COUNT];

fn times(a: Bands, b: Bands) -> Bands {
    std::array::from_fn(|band| a[band] * b[band])
}

// -----------------------------------------------------------------------------
// Scenes: quads and closed slabs, with the exact image-source reference
// -----------------------------------------------------------------------------

/// Per-band acoustic coefficients of one surface.
#[derive(Clone, Copy)]
struct Surface {
    absorption: [f32; 8],
    scattering: [f32; 8],
    transmission: [f32; 8],
    transmission_phase: [f32; 8],
    reflection_phase: [f32; 8],
}

impl Surface {
    /// A smooth, opaque surface.
    fn mirror(absorption: [f32; 8], reflection_phase: [f32; 8]) -> Self {
        Self {
            absorption,
            scattering: [0.0; 8],
            transmission: [0.0; 8],
            transmission_phase: [0.0; 8],
            reflection_phase,
        }
    }

    fn material(&self, id: u32) -> Material {
        Material {
            id,
            absorption: self.absorption,
            scattering: self.scattering,
            transmission: self.transmission,
            transmission_phase: self.transmission_phase,
            reflection_phase: self.reflection_phase,
            roughness: 0.0,
        }
    }

    /// Pressure factor of the mirror part of a reflection.
    fn reflection(&self) -> Bands {
        std::array::from_fn(|band| {
            Complex::polar(
                f64::from((1.0 - self.absorption[band]) * (1.0 - self.scattering[band])).sqrt(),
                f64::from(self.reflection_phase[band]),
            )
        })
    }

    /// Pressure factor of entering the object.
    fn transmission(&self) -> Bands {
        std::array::from_fn(|band| {
            Complex::polar(
                f64::from(self.transmission[band]).sqrt(),
                f64::from(self.transmission_phase[band]),
            )
        })
    }

    fn reflects(&self) -> bool {
        self.reflection().iter().any(|factor| factor.abs() > 0.0)
    }

    fn transmits(&self) -> bool {
        self.transmission.iter().any(|&value| value > 0.0)
    }
}

/// A rectangle with corner `corner` and orthogonal edges `u`, `v`. Faces of a
/// closed object have `u x v` pointing out of it, reflect only from outside
/// and are entered when crossed inward.
#[derive(Clone, Copy)]
struct Quad {
    corner: DVec3,
    u: DVec3,
    v: DVec3,
    surface: usize,
    closed: bool,
}

impl Quad {
    fn normal(&self) -> DVec3 {
        self.u.cross(self.v).normalize()
    }

    /// Distance from `point`, on the quad's plane, to its boundary: positive
    /// inside, negative outside.
    fn signed_inside(&self, point: DVec3) -> f64 {
        let (length_u, length_v) = (self.u.length(), self.v.length());
        let a = (point - self.corner).dot(self.u) / length_u;
        let b = (point - self.corner).dot(self.v) / length_v;
        let dx = (-a).max(a - length_u);
        let dy = (-b).max(b - length_v);
        if dx <= 0.0 && dy <= 0.0 {
            -dx.max(dy)
        } else {
            -dx.max(0.0).hypot(dy.max(0.0))
        }
    }

    /// Where the open segment crosses the quad's plane, as its parameter and
    /// the crossing's signed distance to the quad boundary.
    fn crossing(&self, start: DVec3, end: DVec3) -> Option<(f64, f64)> {
        let normal = self.normal();
        let denominator = (end - start).dot(normal);
        if denominator.abs() < 1.0e-12 {
            return None;
        }
        let t = (self.corner - start).dot(normal) / denominator;
        (t > 1.0e-9 && t < 1.0 - 1.0e-9).then(|| (t, self.signed_inside(start + (end - start) * t)))
    }

    fn mirror(&self, point: DVec3) -> DVec3 {
        let normal = self.normal();
        point - 2.0 * (point - self.corner).dot(normal) * normal
    }
}

/// Orthonormal frame placing local coordinates in the world.
#[derive(Clone, Copy)]
struct Frame {
    origin: DVec3,
    rotation: DQuat,
}

impl Frame {
    fn identity() -> Self {
        Self {
            origin: DVec3::ZERO,
            rotation: DQuat::IDENTITY,
        }
    }

    /// The frame whose local z axis is `normal`.
    fn plane(origin: DVec3, normal: DVec3) -> Self {
        Self {
            origin,
            rotation: DQuat::from_rotation_arc(DVec3::Z, normal.normalize()),
        }
    }

    fn at(&self, x: f64, y: f64, z: f64) -> DVec3 {
        self.origin + self.rotation * DVec3::new(x, y, z)
    }

    fn direction(&self, local: DVec3) -> DVec3 {
        self.rotation * local
    }
}

#[derive(Clone, Default)]
struct Layout {
    quads: Vec<Quad>,
    surfaces: Vec<Surface>,
}

impl Layout {
    fn surface(&mut self, surface: Surface) -> usize {
        self.surfaces.push(surface);
        self.surfaces.len() - 1
    }

    /// Open rectangle from `corner` along local `u` and `v`.
    fn quad(&mut self, frame: Frame, corner: DVec3, u: DVec3, v: DVec3, surface: usize) {
        self.quads.push(Quad {
            corner: frame.at(corner.x, corner.y, corner.z),
            u: frame.direction(u),
            v: frame.direction(v),
            surface,
            closed: false,
        });
    }

    /// The square of the given half size centred on the frame's local z = 0
    /// plane.
    fn plane(&mut self, frame: Frame, height: f64, half_size: f64, surface: usize) {
        self.quad(
            frame,
            DVec3::new(-half_size, -half_size, height),
            DVec3::X * 2.0 * half_size,
            DVec3::Y * 2.0 * half_size,
            surface,
        );
    }

    /// Six faces of the local box between `min` and `max`, open (each face
    /// reflects from both sides) or closed (an object with an inside).
    fn cuboid(&mut self, frame: Frame, min: DVec3, max: DVec3, surface: usize, closed: bool) {
        let size = max - min;
        for axis in 0..3 {
            let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
            let edge = |index: usize| {
                let mut vector = DVec3::ZERO;
                vector[index] = size[index];
                vector
            };
            let mut high = min;
            high[axis] = max[axis];
            // e_b x e_c = e_axis, so the high face's edges (b, c) point its
            // normal out of the box, and the low face's swapped edges too.
            for (corner, u, v) in [(high, edge(b), edge(c)), (min, edge(c), edge(b))] {
                self.quads.push(Quad {
                    corner: frame.at(corner.x, corner.y, corner.z),
                    u: frame.direction(u),
                    v: frame.direction(v),
                    surface,
                    closed,
                });
            }
        }
    }

    fn description(&self) -> SceneDescription {
        let point = |p: DVec3| p.as_vec3();
        SceneDescription {
            meshes: self
                .quads
                .iter()
                .enumerate()
                .map(|(index, quad)| {
                    let a = quad.corner;
                    let b = a + quad.u;
                    let c = b + quad.v;
                    let d = a + quad.v;
                    MeshAsset {
                        id: index as u32 + 1,
                        // Counter-clockwise seen from the u x v side.
                        vertices: [a, b, c, a, c, d].map(point).to_vec(),
                        indices: Vec::new(),
                    }
                })
                .collect(),
            materials: self
                .surfaces
                .iter()
                .enumerate()
                .map(|(index, surface)| surface.material(index as u32 + 1))
                .collect(),
            objects: self
                .quads
                .iter()
                .enumerate()
                .map(|(index, quad)| SceneObject {
                    id: index as u32 + 1,
                    mesh_id: index as u32 + 1,
                    material_id: quad.surface as u32 + 1,
                    transform: Mat4::IDENTITY,
                    active: true,
                })
                .collect(),
            diffraction_edges: Vec::new(),
        }
    }
}

/// One exact arrival: an image source's unfolded length and pressure.
struct Arrival {
    length: f64,
    amplitude: Bands,
    reflections: usize,
}

/// The exact arrivals, and per band the smallest distance, in Fresnel radii,
/// between any candidate's surface crossing and a quad boundary.
struct Reference {
    arrivals: Vec<Arrival>,
    margin: [f64; BAND_COUNT],
}

fn maximum_path_length() -> f64 {
    f64::from(SPEED_OF_SOUND_METERS_PER_SECOND) * f64::from(IR_SAMPLES) / f64::from(SAMPLE_RATE)
}

/// Every image source the tracer can reach with `max_bounces` interactions:
/// reflections, plus objects entered before the last reflection, as the
/// tracer counts them.
fn reference(layout: &Layout, source: DVec3, listener: DVec3, max_bounces: u32) -> Reference {
    let mut reference = Reference {
        arrivals: Vec::new(),
        margin: [f64::INFINITY; BAND_COUNT],
    };
    let mut sequence = Vec::new();
    explore(
        layout,
        source,
        listener,
        max_bounces,
        &mut sequence,
        &mut reference,
    );
    reference
}

fn explore(
    layout: &Layout,
    source: DVec3,
    listener: DVec3,
    max_bounces: u32,
    sequence: &mut Vec<usize>,
    reference: &mut Reference,
) {
    evaluate(layout, source, listener, max_bounces, sequence, reference);
    if sequence.len() as u32 >= max_bounces {
        return;
    }
    for quad in 0..layout.quads.len() {
        if sequence.last() == Some(&quad) || !layout.surfaces[layout.quads[quad].surface].reflects()
        {
            continue;
        }
        sequence.push(quad);
        explore(layout, source, listener, max_bounces, sequence, reference);
        sequence.pop();
    }
}

/// Checks the path that reflects off `sequence` in order from the listener.
fn evaluate(
    layout: &Layout,
    source: DVec3,
    listener: DVec3,
    max_bounces: u32,
    sequence: &[usize],
    reference: &mut Reference,
) {
    let count = sequence.len();
    let mut images = vec![DVec3::ZERO; count];
    let mut image = source;
    for k in (0..count).rev() {
        image = layout.quads[sequence[k]].mirror(image);
        images[k] = image;
    }
    let total = listener.distance(if count == 0 {
        source
    } else {
        images[0]
    });
    if total > maximum_path_length() - 1.0 {
        return;
    }

    // Conditions as (signed distance to the boundary that decides them,
    // unfolded distance from the listener): the path is valid when all are
    // positive. Transmissive crossings do not decide validity but change the
    // amplitude, so they count as conditions with their absolute distance.
    let mut conditions: Vec<(f64, f64)> = Vec::new();
    let mut amplitude = [Complex::ONE; BAND_COUNT];
    let mut interactions = count as u32;
    let mut start = listener;
    let mut start_quad = None;
    let mut travelled = 0.0;
    for k in 0..=count {
        let end_quad = (k < count).then(|| sequence[k]);
        let end = match end_quad {
            Some(index) => {
                let quad = &layout.quads[index];
                let normal = quad.normal();
                let toward = images[k] - start;
                let denominator = toward.dot(normal);
                if denominator.abs() < 1.0e-12 || (quad.closed && denominator > 0.0) {
                    return;
                }
                let t = (quad.corner - start).dot(normal) / denominator;
                if !(t > 1.0e-9 && t < 1.0 - 1.0e-9) {
                    // A reflection point on the previous one's plane, as
                    // when a path runs into the line where two walls meet,
                    // sits on an edge: the exact answer is undefined there.
                    if t > -1.0e-6 && t < 1.0 + 1.0e-6 {
                        reference.margin = [0.0; BAND_COUNT];
                    }
                    return;
                }
                start + toward * t
            }
            None => source,
        };
        let segment = start.distance(end);
        for (index, quad) in layout.quads.iter().enumerate() {
            if Some(index) == start_quad || Some(index) == end_quad {
                continue;
            }
            let Some((t, signed)) = quad.crossing(start, end) else {
                continue;
            };
            let at = travelled + t * segment;
            let surface = &layout.surfaces[quad.surface];
            if quad.closed && surface.transmits() {
                conditions.push((signed.abs(), at));
                if signed > 0.0 && (end - start).dot(quad.normal()) < 0.0 {
                    amplitude = times(amplitude, surface.transmission());
                    // Only the tracer's own path segments spend
                    // interactions; the final connection to the source
                    // does not.
                    if k < count {
                        interactions += 1;
                    }
                }
            } else {
                conditions.push((-signed, at));
            }
        }
        if let Some(index) = end_quad {
            let quad = &layout.quads[index];
            conditions.push((quad.signed_inside(end), travelled + segment));
            amplitude = times(amplitude, layout.surfaces[quad.surface].reflection());
        }
        travelled += segment;
        start = end;
        start_quad = end_quad;
    }
    if interactions > max_bounces {
        return;
    }

    let valid = conditions.iter().all(|&(signed, _)| signed > 0.0);
    for band in 0..BAND_COUNT {
        let wavelength = f64::from(SPEED_OF_SOUND_METERS_PER_SECOND / BAND_CENTERS_HZ[band]);
        let radii = |(signed, at): (f64, f64)| {
            let fresnel = (wavelength * at * (total - at) / total).max(0.0).sqrt();
            if fresnel > 0.0 {
                signed.abs() / fresnel
            } else {
                f64::INFINITY
            }
        };
        let margin = if valid {
            conditions
                .iter()
                .copied()
                .map(radii)
                .fold(f64::INFINITY, f64::min)
        } else {
            // How far the furthest violated condition is from flipping.
            conditions
                .iter()
                .copied()
                .filter(|&(signed, _)| signed <= 0.0)
                .map(radii)
                .fold(0.0, f64::max)
        };
        reference.margin[band] = reference.margin[band].min(margin);
    }
    if valid {
        reference.arrivals.push(Arrival {
            length: total,
            amplitude: amplitude.map(|value| value * (1.0 / total)),
            reflections: count,
        });
    }
}

// -----------------------------------------------------------------------------
// Tracing and comparison
// -----------------------------------------------------------------------------

/// Picks the source and listener, one from each list and at least a metre
/// apart, whose candidate paths keep farthest from every quad edge at 250 Hz,
/// so that the exact image solution holds in as many bands as possible.
fn clearest_ends(
    layout: &Layout,
    sources: &[DVec3],
    listeners: &[DVec3],
    bounces: u32,
) -> (DVec3, DVec3) {
    let mut best = (f64::NEG_INFINITY, sources[0], listeners[0]);
    for &source in sources {
        for &listener in listeners {
            if source.distance(listener) < 1.0 {
                continue;
            }
            let margin = reference(layout, source, listener, bounces).margin[2];
            if margin > best.0 {
                best = (margin, source, listener);
            }
        }
    }
    (best.1, best.2)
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

fn pipeline(gpu: &VkBackend, rays: u32, bounces: u32, seed: u32) -> SoundResult<AcousticPipeline> {
    AcousticPipeline::new(
        gpu,
        AcousticPipelineConfig {
            sound: SoundConfig {
                output_channels: OutputChannels::Mono,
                sample_rate: SAMPLE_RATE,
                ir_num_samples: IR_SAMPLES,
            },
            tracing: AcousticsConfig {
                listener_ray_count: rays,
                max_bounces: bounces,
                minimum_throughput: 0.0,
                sampling_seed: seed,
                air: None,
                band_count: 8,
            },
            head_model: HeadModelConfig::default(),
        },
    )
}

/// One case: a scene, both ends, and what the comparison demands.
struct Case {
    label: String,
    layout: Layout,
    source: DVec3,
    listener: DVec3,
    /// Largest relative complex error of an arrival in a checked band.
    tolerance: f64,
    /// Largest pressure, relative to all exact arrivals, outside every
    /// arrival's window in a checked band; `None` skips the check (diffuse
    /// sound arrives everywhere).
    stray: Option<f64>,
}

impl Case {
    fn new(label: impl Into<String>, layout: &Layout, source: DVec3, listener: DVec3) -> Self {
        Self {
            label: label.into(),
            layout: layout.clone(),
            source,
            listener,
            tolerance: 0.03,
            stray: Some(0.02),
        }
    }

    fn tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    fn stray(mut self, stray: Option<f64>) -> Self {
        self.stray = stray;
        self
    }

    /// The same case with source and listener swapped.
    fn swapped(&self) -> Self {
        Self {
            label: format!("{} (swapped)", self.label),
            layout: self.layout.clone(),
            source: self.listener,
            listener: self.source,
            tolerance: self.tolerance,
            stray: self.stray,
        }
    }
}

/// Arrivals whose windows overlap, compared as one.
struct Cluster {
    first: usize,
    last: usize,
    expected: Bands,
    reflections: Vec<usize>,
}

fn arrival_sample(length: f64) -> usize {
    (length / f64::from(SPEED_OF_SOUND_METERS_PER_SECOND) * f64::from(SAMPLE_RATE)).round() as usize
}

/// Traces the case once and returns a line per failed check. A listener hears
/// one trace, so every trace must hold on its own; nothing is averaged.
fn run(
    gpu: &VkBackend,
    pipeline: &AcousticPipeline,
    bounces: u32,
    case: &Case,
) -> SoundResult<Vec<String>> {
    let mut manager = SceneManager::new();
    manager.load(case.layout.description())?;
    let query = AcousticQuery {
        query_id: 0,
        source: PointSource::new(case.source.as_vec3()),
        listener: ListenerPose::new(case.listener.as_vec3(), Vec3::X, Vec3::Z),
    }
    .canonicalized()?;
    let histogram = pipeline.trace_band_amplitude(gpu, &mut manager, &query)?;
    let traced = |sample: usize, band: usize| Complex {
        re: f64::from(
            histogram[TracedBands::OCTAVES.amplitude_index(sample, 0, AMPLITUDE_REAL, band)],
        ),
        im: f64::from(
            histogram[TracedBands::OCTAVES.amplitude_index(sample, 0, AMPLITUDE_IMAGINARY, band)],
        ),
    };

    let reference = reference(&case.layout, case.source, case.listener, bounces);
    let mut arrivals: Vec<&Arrival> = reference.arrivals.iter().collect();
    arrivals.sort_by(|a, b| a.length.total_cmp(&b.length));
    let mut clusters: Vec<Cluster> = Vec::new();
    for arrival in arrivals {
        let sample = arrival_sample(arrival.length);
        match clusters.last_mut() {
            Some(cluster) if sample <= cluster.last + 2 * WINDOW => {
                cluster.last = sample;
                cluster.expected =
                    std::array::from_fn(|band| cluster.expected[band] + arrival.amplitude[band]);
                cluster.reflections.push(arrival.reflections);
            }
            _ => clusters.push(Cluster {
                first: sample,
                last: sample,
                expected: arrival.amplitude,
                reflections: vec![arrival.reflections],
            }),
        }
    }

    let checked: [bool; BAND_COUNT] =
        std::array::from_fn(|band| reference.margin[band] >= FRESNEL_MARGIN);
    println!(
        "\n{}: {} arrivals in {} clusters; Fresnel margins {:?}",
        case.label,
        reference.arrivals.len(),
        clusters.len(),
        reference.margin.map(|m| (m * 10.0).round() / 10.0)
    );
    println!(
        "  delay ms   orders     per band: traced/exact magnitude, phase error (rad); * = not checked"
    );
    let mut failures = Vec::new();
    let mut in_window = vec![false; IR_SAMPLES as usize];
    for cluster in &clusters {
        let range = cluster.first.saturating_sub(WINDOW)
            ..=(cluster.last + WINDOW).min(IR_SAMPLES as usize - 1);
        for sample in range.clone() {
            in_window[sample] = true;
        }
        let mut line = format!(
            "  {:8.3}  {:<9}",
            cluster.first as f64 / f64::from(SAMPLE_RATE) * 1000.0,
            format!("{:?}", cluster.reflections)
        );
        for band in 0..BAND_COUNT {
            let sum = range
                .clone()
                .fold(Complex::default(), |sum, sample| sum + traced(sample, band));
            let expected = cluster.expected[band];
            let error = (sum - expected).abs() / expected.abs().max(1.0e-12);
            let phase = (sum.arg() - expected.arg() + std::f64::consts::PI)
                .rem_euclid(std::f64::consts::TAU)
                - std::f64::consts::PI;
            line += &format!(
                " {:6.3}{:+6.3}{}",
                sum.abs() / expected.abs().max(1.0e-12),
                phase,
                if checked[band] {
                    ' '
                } else {
                    '*'
                }
            );
            if checked[band] && !(error <= case.tolerance) {
                failures.push(format!(
                    "{}: arrival at {:.3} ms (orders {:?}), band {band}: traced {:.6}∠{:.4}, exact {:.6}∠{:.4}, error {:.4}",
                    case.label,
                    cluster.first as f64 / f64::from(SAMPLE_RATE) * 1000.0,
                    cluster.reflections,
                    sum.abs(),
                    sum.arg(),
                    expected.abs(),
                    expected.arg(),
                    error
                ));
            }
        }
        println!("{line}");
    }

    let exact_total: [f64; BAND_COUNT] = std::array::from_fn(|band| {
        reference
            .arrivals
            .iter()
            .map(|arrival| arrival.amplitude[band].abs())
            .sum()
    });
    let stray: [f64; BAND_COUNT] = std::array::from_fn(|band| {
        (0..IR_SAMPLES as usize)
            .filter(|&sample| !in_window[sample])
            .map(|sample| traced(sample, band).abs())
            .sum::<f64>()
            / exact_total[band].max(1.0e-12)
    });
    println!(
        "  stray pressure outside the arrivals, relative: {:?}",
        stray.map(|value| (value * 1.0e4).round() / 1.0e4)
    );
    // Where the largest stray pressure lands, in the top band, to tell a
    // missing image from blur.
    let mut strays: Vec<(usize, f64)> = (0..IR_SAMPLES as usize)
        .filter(|&sample| !in_window[sample])
        .map(|sample| (sample, traced(sample, BAND_COUNT - 1).abs()))
        .filter(|&(_, size)| size > 0.0)
        .collect();
    strays.sort_by(|a, b| b.1.total_cmp(&a.1));
    if !strays.is_empty() {
        println!(
            "  largest stray samples (ms, pressure): {:?}",
            strays
                .iter()
                .take(5)
                .map(|&(sample, size)| (
                    (sample as f64 / f64::from(SAMPLE_RATE) * 1.0e6).round() / 1.0e3,
                    (size * 1.0e5).round() / 1.0e5
                ))
                .collect::<Vec<_>>()
        );
    }
    if let Some(limit) = case.stray {
        for band in (0..BAND_COUNT).filter(|&band| checked[band]) {
            if !(stray[band] <= limit) {
                failures.push(format!(
                    "{}: band {band}: stray pressure {:.4} of the exact total, limit {limit}",
                    case.label, stray[band]
                ));
            }
        }
    }
    Ok(failures)
}

fn run_all(gpu: &VkBackend, rays: u32, bounces: u32, cases: &[Case]) -> SoundResult<()> {
    run_seeds(gpu, rays, bounces, 1, cases)
}

/// Runs every case with `seeds` different random streams, checking each
/// trace on its own: a case whose paths make random choices must hold for
/// every seed, not just on average.
fn run_seeds(
    gpu: &VkBackend,
    rays: u32,
    bounces: u32,
    seeds: u32,
    cases: &[Case],
) -> SoundResult<()> {
    let mut failures = Vec::new();
    for seed in 0..seeds {
        let pipeline = pipeline(gpu, rays, bounces, 29 + seed)?;
        for case in cases {
            let label = format!("{} [seed {}]", case.label, 29 + seed);
            let seeded = Case {
                label,
                layout: case.layout.clone(),
                ..*case
            };
            failures.extend(run(gpu, &pipeline, bounces, &seeded)?);
        }
    }
    assert!(
        failures.is_empty(),
        "{} failed checks:\n{}",
        failures.len(),
        failures.join("\n")
    );
    Ok(())
}

// -----------------------------------------------------------------------------
// Materials
// -----------------------------------------------------------------------------

/// A hard surface whose absorption and phase change from band to band.
fn banded_mirror() -> Surface {
    Surface::mirror(
        [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        [-1.5, -1.0, -0.5, 0.0, 0.4, 0.8, 1.2, 1.6],
    )
}

/// A second hard surface, different in every band.
fn other_mirror() -> Surface {
    Surface::mirror(
        [0.3, 0.2, 0.15, 0.1, 0.05, 0.02, 0.01, 0.0],
        [0.7, 0.5, 0.3, 0.1, -0.1, -0.3, -0.5, -0.7],
    )
}

/// An object that lets part of the sound through and absorbs the rest.
fn panel(transmission: [f32; 8], transmission_phase: [f32; 8]) -> Surface {
    Surface {
        absorption: [1.0; 8],
        scattering: [0.0; 8],
        transmission,
        transmission_phase,
        reflection_phase: [0.0; 8],
    }
}

fn polar_point(radius: f64, angle: f64, height: f64) -> DVec3 {
    DVec3::new(radius * angle.cos(), radius * angle.sin(), height)
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn direct_sound_is_exact_at_any_distance_and_direction() -> SoundResult<()> {
    // Free field: one arrival, 1 / d in every band at the sample of d, and
    // nothing else, from 5 cm to 200 m.
    let empty = Layout::default();
    let listener = DVec3::new(0.3, -1.2, 0.7);
    let cases: Vec<Case> = [
        (0.05, DVec3::new(1.0, 0.0, 0.0)),
        (0.37, DVec3::new(-0.3, 0.8, 0.5)),
        (2.0, DVec3::new(0.0, 0.0, -1.0)),
        (19.3, DVec3::new(0.577, -0.577, 0.577)),
        (97.0, DVec3::new(-0.9, -0.1, 0.42)),
        (200.0, DVec3::new(0.2, 0.97, -0.1)),
    ]
    .into_iter()
    .map(|(distance, direction)| {
        Case::new(
            format!("free field {distance} m"),
            &empty,
            listener + direction.normalize() * distance,
            listener,
        )
        .tolerance(1.0e-4)
        .stray(Some(1.0e-6))
    })
    .collect();
    run_all(&VkBackend::new()?, RAYS, 2, &cases)
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn one_mirror_at_any_incidence_and_tilt() -> SoundResult<()> {
    // One large tilted plane: the image arrives with sqrt(1 - a) at the
    // reflection phase, at normal and grazing incidence, with either end a
    // couple of centimetres from the plane, and both ways round.
    let frame = Frame::plane(DVec3::new(0.3, -0.2, 0.1), DVec3::new(0.2, -0.35, 1.0));
    let mut layout = Layout::default();
    let surface = layout.surface(banded_mirror());
    layout.plane(frame, 0.0, 150.0, surface);
    let mut cases = Vec::new();
    for (label, source, listener) in [
        ("normal incidence", (0.0, 0.0, 2.0), (0.0, 0.0, 0.7)),
        ("oblique", (-1.0, 0.5, 1.5), (3.0, -0.2, 0.9)),
        ("grazing, 89 degrees", (-15.0, 0.0, 0.3), (15.0, 0.5, 0.25)),
        (
            "listener 2 cm from the plane",
            (1.0, 2.0, 3.0),
            (0.0, 0.0, 0.02),
        ),
        (
            "source 2 cm from the plane",
            (0.0, 0.0, 0.02),
            (2.0, 1.0, 1.5),
        ),
        ("far apart", (-40.0, 10.0, 5.0), (40.0, -5.0, 8.0)),
    ] {
        let case = Case::new(
            format!("one mirror, {label}"),
            &layout,
            frame.at(source.0, source.1, source.2),
            frame.at(listener.0, listener.1, listener.2),
        );
        cases.push(case.swapped());
        cases.push(case);
    }
    run_all(&VkBackend::new()?, RAYS, 1, &cases)
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn wedges_of_any_opening_reflect_every_valid_image() -> SoundResult<()> {
    // Two planes meeting along a line, opened from 30 to 135 degrees, each
    // of its own material: every image up to fourth order that is valid
    // arrives with the product of its walls' factors, and no other.
    let mut cases = Vec::new();
    for degrees in [30.0_f64, 50.0, 60.0, 90.0, 135.0] {
        let opening = degrees.to_radians();
        let mut layout = Layout::default();
        let first = layout.surface(banded_mirror());
        let second = layout.surface(other_mirror());
        let frame = Frame::identity();
        let side = |angle: f64| polar_point(60.0, angle, 0.0);
        layout.quad(
            frame,
            DVec3::new(0.0, 0.0, -60.0),
            side(0.0),
            DVec3::Z * 120.0,
            first,
        );
        layout.quad(
            frame,
            DVec3::new(0.0, 0.0, -60.0),
            side(opening),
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
        let (source, listener) = clearest_ends(&layout, &inside, &inside, 4);
        let case = Case::new(format!("{degrees} degree wedge"), &layout, source, listener);
        cases.push(case.swapped());
        cases.push(case);
    }
    run_all(&VkBackend::new()?, RAYS, 4, &cases)
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn parallel_planes_reflect_to_high_order() -> SoundResult<()> {
    // A tilted floor and ceiling of different materials: images up to sixth
    // order, each with the factors of the walls it alternates between.
    let frame = Frame::plane(DVec3::new(-0.4, 0.2, 0.0), DVec3::new(-0.1, 0.25, 1.0));
    let mut layout = Layout::default();
    let floor = layout.surface(banded_mirror());
    let ceiling = layout.surface(other_mirror());
    layout.plane(frame, 0.0, 150.0, floor);
    layout.plane(frame, 3.1, 150.0, ceiling);
    let case = Case::new(
        "floor and ceiling",
        &layout,
        frame.at(0.0, 0.0, 1.0),
        frame.at(2.3, 0.7, 2.2),
    );
    run_all(&VkBackend::new()?, RAYS, 6, &[case.swapped(), case])
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn a_shoebox_reflects_every_image_to_second_order() -> SoundResult<()> {
    // A rotated rectangular hall with a different floor: every image is
    // valid in a box, and arrives with its walls' factors. The more images,
    // the surer one of them passes near an edge in Fresnel terms, so the
    // hall is large and stops at second order; in a small room, or at third
    // order, no band could be checked (`reference` still finds all 63 images
    // up to third order; the bands just stay unchecked).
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
    let (source, listener) = clearest_ends(&layout, &inside, &inside, 2);
    let case = Case::new("shoebox", &layout, source, listener);
    run_all(&VkBackend::new()?, RAYS, 2, &[case.swapped(), case])
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn direct_sound_through_tilted_panels_is_exact() -> SoundResult<()> {
    // Closed panels crossed at steep angles, of different thickness and
    // material: the direct sound takes each one's factor once.
    let first = panel(
        [0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01],
        [-0.2, -0.4, -0.6, -0.8, -1.0, -1.2, -1.4, -1.5],
    );
    let second = panel(
        [0.9, 0.8, 0.6, 0.4, 0.3, 0.2, 0.15, 0.1],
        [0.1, 0.0, -0.1, -0.3, -0.6, -0.9, -1.2, -2.0],
    );
    let source = DVec3::new(-3.0, 0.2, 0.1);
    let listener = DVec3::new(3.0, -0.3, 0.4);
    let slab = |layout: &mut Layout, center: f64, thickness: f64, degrees: f64, surface| {
        let frame = Frame {
            origin: DVec3::new(center, 0.0, 0.0),
            rotation: DQuat::from_rotation_z(degrees.to_radians()),
        };
        let half = thickness / 2.0;
        layout.cuboid(
            frame,
            DVec3::new(-half, -20.0, -20.0),
            DVec3::new(half, 20.0, 20.0),
            surface,
            true,
        );
    };
    let mut cases = Vec::new();
    for (label, slabs) in [
        ("thin panel at 70 degrees", vec![(0.0, 0.1, 70.0, 0)]),
        ("thick panel at 80 degrees", vec![(0.0, 1.5, 80.0, 1)]),
        ("source 5 cm from a panel", vec![(-2.9, 0.1, 0.0, 0)]),
        (
            "three panels, mixed",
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
            slab(&mut layout, center, thickness, degrees, surfaces[surface]);
        }
        let case = Case::new(format!("direct, {label}"), &layout, source, listener)
            .tolerance(1.0e-4)
            .stray(Some(1.0e-6));
        cases.push(case.swapped());
        cases.push(case);
    }
    run_all(&VkBackend::new()?, RAYS, 0, &cases)
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn reflections_through_and_off_partly_transmissive_walls() -> SoundResult<()> {
    // A wall that reflects part of the sound, lets part through and absorbs
    // the rest, in front of a mirror: reflections off both of its faces,
    // reflections behind it reached through it once or twice, and the
    // direct sound through it, each with its own factors.
    let wall = Surface {
        absorption: [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
        scattering: [0.0; 8],
        transmission: [0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15],
        transmission_phase: [-0.3, -0.5, -0.7, -0.9, -1.1, -1.3, -1.5, -1.7],
        reflection_phase: [0.2, 0.1, 0.0, -0.1, -0.2, -0.3, -0.4, -0.5],
    };
    let mut cases = Vec::new();
    for (label, frame) in [
        ("upright", Frame::identity()),
        (
            "rotated",
            Frame {
                origin: DVec3::new(0.5, 1.0, -0.3),
                rotation: DQuat::from_axis_angle(DVec3::new(1.0, 0.4, -0.6).normalize(), 1.1),
            },
        ),
    ] {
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
        cases.push(Case::new(
            format!("{label}, both ends in front of the wall"),
            &layout,
            frame.at(-1.5, 0.4, 0.2),
            frame.at(-3.0, -0.5, -0.3),
        ));
        let behind = Case::new(
            format!("{label}, source between wall and mirror"),
            &layout,
            frame.at(1.2, 0.3, -0.2),
            frame.at(-2.0, -0.4, 0.5),
        );
        cases.push(behind.swapped());
        cases.push(behind);
    }
    // Paths make random choices at the wall, so every one of several traces
    // must hold, not just one lucky one.
    run_seeds(&VkBackend::new()?, RAYS, 4, 4, &cases)
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn mirror_echoes_after_a_rough_bounce_hold_in_every_trace() -> SoundResult<()> {
    // A partly rough floor and ceiling: every image up to third order still
    // arrives with sqrt((1 - a)(1 - s)) per reflection. Paths continuing
    // past a rough wall pick mirror or scattered at random, so every trace
    // is checked on its own. The scattered part has random signs, so it only
    // adds noise around the arrivals and the stray check is off.
    let frame = Frame::plane(DVec3::new(-0.4, 0.2, 0.0), DVec3::new(-0.1, 0.25, 1.0));
    let mut layout = Layout::default();
    let mut floor = banded_mirror();
    floor.scattering = [0.1, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4];
    let mut ceiling = other_mirror();
    ceiling.scattering = [0.05, 0.1, 0.1, 0.15, 0.2, 0.2, 0.25, 0.3];
    let floor = layout.surface(floor);
    let ceiling = layout.surface(ceiling);
    layout.plane(frame, 0.0, 150.0, floor);
    layout.plane(frame, 3.1, 150.0, ceiling);
    let case = Case::new(
        "rough floor and ceiling",
        &layout,
        frame.at(0.0, 0.0, 1.0),
        frame.at(2.3, 0.7, 2.2),
    )
    .stray(None);
    run_seeds(&VkBackend::new()?, RAYS, 3, 4, &[case])
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn scattering_keeps_the_mirror_share_of_a_reflection() -> SoundResult<()> {
    // A rough plane: the image still arrives at its delay with
    // sqrt((1 - a)(1 - s)); the scattered part has random signs, so it only
    // adds noise there.
    let frame = Frame::plane(DVec3::ZERO, DVec3::new(0.3, 0.1, 1.0));
    let mut layout = Layout::default();
    let mut rough = banded_mirror();
    rough.scattering = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.2, 0.05];
    let surface = layout.surface(rough);
    layout.plane(frame, 0.0, 150.0, surface);
    let case = Case::new(
        "rough plane",
        &layout,
        frame.at(-1.0, 0.5, 1.5),
        frame.at(3.0, -0.2, 0.9),
    )
    .tolerance(0.05)
    .stray(None);
    run_all(&VkBackend::new()?, RAYS, 1, &[case.swapped(), case])
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn reflections_hold_with_few_rays() -> SoundResult<()> {
    // The mirror lobes are never narrower than one ray, so 64 thousand rays
    // already return the exact images.
    let frame = Frame::plane(DVec3::new(-0.4, 0.2, 0.0), DVec3::new(-0.1, 0.25, 1.0));
    let mut layout = Layout::default();
    let floor = layout.surface(banded_mirror());
    let ceiling = layout.surface(other_mirror());
    layout.plane(frame, 0.0, 150.0, floor);
    layout.plane(frame, 3.1, 150.0, ceiling);
    let case = Case::new(
        "floor and ceiling, 65536 rays",
        &layout,
        frame.at(0.0, 0.0, 1.0),
        frame.at(2.3, 0.7, 2.2),
    )
    .tolerance(0.05)
    .stray(Some(0.05));
    run_all(&VkBackend::new()?, 65_536, 3, &[case])
}

// -----------------------------------------------------------------------------
// Checks of the reference itself (no GPU)
// -----------------------------------------------------------------------------

#[test]
fn reference_finds_the_known_images_of_a_right_angle_corner() {
    // A 90 degree corner has exactly three images up to second order: one per
    // wall and the corner image, which both orders reach as one path.
    let mut layout = Layout::default();
    let surface = layout.surface(Surface::mirror([0.0; 8], [0.0; 8]));
    let frame = Frame::identity();
    layout.quad(
        frame,
        DVec3::new(0.0, 0.0, -60.0),
        DVec3::X * 60.0,
        DVec3::Z * 120.0,
        surface,
    );
    layout.quad(
        frame,
        DVec3::new(0.0, 0.0, -60.0),
        DVec3::Y * 60.0,
        DVec3::Z * 120.0,
        surface,
    );
    let source = DVec3::new(1.0, 2.0, 0.0);
    let listener = DVec3::new(3.0, 1.5, 0.5);
    let reference = reference(&layout, source, listener, 4);
    let mut lengths: Vec<f64> = reference
        .arrivals
        .iter()
        .map(|arrival| arrival.length)
        .collect();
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
fn reference_counts_each_panel_once_and_skips_the_inside_faces() {
    // A closed panel between the ends: the direct sound takes its factor
    // once, and no reflection off its inside faces exists.
    let mut layout = Layout::default();
    let surface = layout.surface(panel([0.25; 8], [-0.5; 8]));
    layout.cuboid(
        Frame::identity(),
        DVec3::new(-0.1, -5.0, -5.0),
        DVec3::new(0.1, 5.0, 5.0),
        surface,
        true,
    );
    let reference = reference(
        &layout,
        DVec3::new(-1.0, 0.0, 0.0),
        DVec3::new(1.0, 0.0, 0.0),
        3,
    );
    assert_eq!(reference.arrivals.len(), 1);
    let direct = reference.arrivals[0].amplitude[0];
    assert!((direct.abs() - 0.5 / 2.0).abs() < 1.0e-12);
    assert!((direct.arg() + 0.5).abs() < 1.0e-12);
}
