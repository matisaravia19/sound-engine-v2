//! Exact geometric-acoustics responses of scenes built from flat rectangles.
//!
//! Without diffraction edges the tracer models geometric acoustics, whose
//! exact answer for flat surfaces is the image-source sum: every valid image
//! arrives at its own delay with `1 / D` times the pressure factors of what
//! it meets, `sqrt((1 - absorption)(1 - scattering))` at the reflection phase
//! per reflection and `sqrt(transmission)` at the transmission phase per
//! closed object entered. [`Layout::images`] enumerates them with full
//! validity and occlusion checks.
//!
//! That answer is sharp at the edges of surfaces; real sound, and the
//! tracer's Fresnel-zone lobes, are not. Within a few Fresnel radii of an
//! edge the two differ by design, so every image search also reports, per
//! band, how close any candidate path, valid or not, comes to a rectangle
//! boundary in Fresnel radii. Callers compare only bands with enough margin.
//!
//! Diffuse (Lambert) reflection has no phase to compare, only energy:
//! [`Layout::lambert_energy`] integrates what one scattering surface sends
//! from the source to the listener, sample by sample.

use super::{Complex, SPEED_OF_SOUND};
use glam::{DQuat, DVec3, Mat4};
use sound_engine::scene::{
    BAND_CENTERS_HZ, BAND_COUNT, Material, MeshAsset, SceneDescription, SceneObject,
};
use std::f64::consts::PI;
use std::ops::Range;

/// Octaves band `band` of `count` traced bands covers, as the tracer groups
/// them: `8 band / count` up to `8 (band + 1) / count`.
pub fn octaves(band: usize, count: usize) -> Range<usize> {
    band * BAND_COUNT / count..(band + 1) * BAND_COUNT / count
}

/// Centre in hertz of band `band` of `count`: the geometric mean of its
/// octave centres, as the tracer uses for air absorption.
pub fn band_center_hz(band: usize, count: usize) -> f64 {
    let octaves = octaves(band, count);
    f64::from(BAND_CENTERS_HZ[octaves.start]) * 2_f64.powf(0.5 * (octaves.len() - 1) as f64)
}

/// Per-octave acoustic coefficients of one surface, as a scene material
/// holds them.
#[derive(Debug, Clone, Copy)]
pub struct Surface {
    /// Energy fraction not reflected, transmission included.
    pub absorption: [f32; BAND_COUNT],
    /// Fraction of the reflected energy scattered diffusely.
    pub scattering: [f32; BAND_COUNT],
    /// Energy fraction let through on entering a closed object.
    pub transmission: [f32; BAND_COUNT],
    /// Phase in radians of the transmitted pressure.
    pub transmission_phase: [f32; BAND_COUNT],
    /// Phase in radians of the specularly reflected pressure.
    pub reflection_phase: [f32; BAND_COUNT],
}

impl Surface {
    /// A smooth, opaque surface.
    pub fn mirror(absorption: [f32; BAND_COUNT], reflection_phase: [f32; BAND_COUNT]) -> Self {
        Self {
            absorption,
            scattering: [0.0; BAND_COUNT],
            transmission: [0.0; BAND_COUNT],
            transmission_phase: [0.0; BAND_COUNT],
            reflection_phase,
        }
    }

    /// An object that lets part of the sound through and absorbs the rest.
    pub fn panel(transmission: [f32; BAND_COUNT], transmission_phase: [f32; BAND_COUNT]) -> Self {
        Self {
            transmission,
            transmission_phase,
            ..Self::mirror([1.0; BAND_COUNT], [0.0; BAND_COUNT])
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

    /// Pressure factors of a mirror reflection and of entering the object,
    /// per traced band. Bands of several octaves take the octaves' mean
    /// energy fractions at their mean phase on the circle, as the tracer
    /// merges materials.
    pub fn factors(&self, band_count: usize) -> Factors {
        let mean = |values: &[f32; BAND_COUNT], octaves: Range<usize>| {
            let count = octaves.len() as f64;
            octaves.map(|octave| f64::from(values[octave])).sum::<f64>() / count
        };
        let phase = |values: &[f32; BAND_COUNT], octaves: Range<usize>| {
            let (sin, cos) = octaves.fold((0.0, 0.0), |(sin, cos), octave| {
                let (s, c) = f64::from(values[octave]).sin_cos();
                (sin + s, cos + c)
            });
            sin.atan2(cos)
        };
        let reflected = self.absorption.map(|a| 1.0 - a);
        let mut factors = Factors::default();
        for band in 0..band_count {
            let octaves = octaves(band, band_count);
            let mirror =
                mean(&reflected, octaves.clone()) * (1.0 - mean(&self.scattering, octaves.clone()));
            factors.reflection.push(Complex::from_polar(
                mirror.max(0.0).sqrt(),
                phase(&self.reflection_phase, octaves.clone()),
            ));
            factors.transmission.push(Complex::from_polar(
                mean(&self.transmission, octaves.clone()).sqrt(),
                phase(&self.transmission_phase, octaves),
            ));
        }
        factors
    }

    fn reflects(&self) -> bool {
        self.absorption
            .iter()
            .zip(self.scattering)
            .any(|(&a, s)| a < 1.0 && s < 1.0)
    }

    fn transmits(&self) -> bool {
        self.transmission.iter().any(|&value| value > 0.0)
    }
}

/// Pressure factors of a surface per traced band.
#[derive(Debug, Clone, Default)]
pub struct Factors {
    /// Mirror part of a reflection.
    pub reflection: Vec<Complex>,
    /// Entering the object.
    pub transmission: Vec<Complex>,
}

/// A rectangle with corner `corner` and orthogonal edges `u`, `v`. Faces of
/// a closed object have `u x v` pointing out of it, reflect only from
/// outside and are entered when crossed inward.
#[derive(Debug, Clone, Copy)]
pub struct Quad {
    /// One corner.
    pub corner: DVec3,
    /// First edge from the corner.
    pub u: DVec3,
    /// Second edge from the corner, orthogonal to `u`.
    pub v: DVec3,
    /// Index into [`Layout::surfaces`].
    pub surface: usize,
    /// Whether it is a face of a closed object.
    pub closed: bool,
}

impl Quad {
    /// Unit normal, `u x v`.
    pub fn normal(&self) -> DVec3 {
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
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    /// World position of the local origin.
    pub origin: DVec3,
    /// Rotation from local to world axes.
    pub rotation: DQuat,
}

impl Frame {
    /// The world frame.
    pub const IDENTITY: Self = Self {
        origin: DVec3::ZERO,
        rotation: DQuat::IDENTITY,
    };

    /// The frame at `origin` whose local z axis is `normal`.
    pub fn plane(origin: DVec3, normal: DVec3) -> Self {
        Self {
            origin,
            rotation: DQuat::from_rotation_arc(DVec3::Z, normal.normalize()),
        }
    }

    /// World position of a local point.
    pub fn at(&self, x: f64, y: f64, z: f64) -> DVec3 {
        self.origin + self.rotation * DVec3::new(x, y, z)
    }

    /// World direction of a local vector.
    pub fn direction(&self, local: DVec3) -> DVec3 {
        self.rotation * local
    }
}

/// A scene of rectangles and the surfaces they are made of.
#[derive(Debug, Clone, Default)]
pub struct Layout {
    /// The rectangles; each becomes one mesh.
    pub quads: Vec<Quad>,
    /// The surfaces the rectangles refer to.
    pub surfaces: Vec<Surface>,
}

/// One exact arrival of [`Layout::images`].
#[derive(Debug, Clone)]
pub struct Image {
    /// Unfolded path length in meters.
    pub length: f64,
    /// Complex pressure per traced band, `1 / length` included.
    pub amplitude: Vec<Complex>,
    /// Number of reflections.
    pub reflections: usize,
}

/// The exact arrivals between two points, with how far the image solution
/// can be trusted.
#[derive(Debug, Clone)]
pub struct Images {
    /// Every valid image.
    pub arrivals: Vec<Image>,
    /// Per traced band, the smallest distance in Fresnel radii between any
    /// candidate path's surface crossing and a quad boundary.
    pub margin: Vec<f64>,
}

impl Layout {
    /// Adds a surface and returns its index.
    pub fn surface(&mut self, surface: Surface) -> usize {
        self.surfaces.push(surface);
        self.surfaces.len() - 1
    }

    /// Open rectangle from local `corner` along local `u` and `v`.
    pub fn quad(&mut self, frame: Frame, corner: DVec3, u: DVec3, v: DVec3, surface: usize) {
        self.quads.push(Quad {
            corner: frame.at(corner.x, corner.y, corner.z),
            u: frame.direction(u),
            v: frame.direction(v),
            surface,
            closed: false,
        });
    }

    /// The square of the given half size centred on the local z axis at
    /// local height `height`, facing local +z.
    pub fn plane(&mut self, frame: Frame, height: f64, half_size: f64, surface: usize) {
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
    pub fn cuboid(&mut self, frame: Frame, min: DVec3, max: DVec3, surface: usize, closed: bool) {
        let size = max - min;
        let edge = |index: usize| {
            let mut vector = DVec3::ZERO;
            vector[index] = size[index];
            vector
        };
        for axis in 0..3 {
            let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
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

    /// The engine scene: one two-triangle mesh per quad, wound
    /// counter-clockwise seen from the `u x v` side, without diffraction
    /// edges.
    pub fn description(&self) -> SceneDescription {
        let id = |index: usize| index as u32 + 1;
        SceneDescription {
            meshes: self
                .quads
                .iter()
                .enumerate()
                .map(|(index, quad)| {
                    let a = quad.corner;
                    let (b, d) = (a + quad.u, a + quad.v);
                    let c = b + quad.v;
                    MeshAsset {
                        id: id(index),
                        vertices: [a, b, c, a, c, d].map(DVec3::as_vec3).to_vec(),
                        indices: Vec::new(),
                    }
                })
                .collect(),
            materials: self
                .surfaces
                .iter()
                .enumerate()
                .map(|(index, s)| s.material(id(index)))
                .collect(),
            objects: self
                .quads
                .iter()
                .enumerate()
                .map(|(index, quad)| SceneObject {
                    id: id(index),
                    mesh_id: id(index),
                    material_id: id(quad.surface),
                    transform: Mat4::IDENTITY,
                    active: true,
                })
                .collect(),
            diffraction_edges: Vec::new(),
        }
    }

    /// Every image the tracer can reach with `max_bounces` interactions
    /// (reflections, plus objects entered before the last reflection, as the
    /// tracer counts them) and a path no longer than `max_length`, in
    /// `band_count` traced bands.
    pub fn images(
        &self,
        source: DVec3,
        listener: DVec3,
        max_bounces: u32,
        max_length: f64,
        band_count: usize,
    ) -> Images {
        let mut search = Search {
            layout: self,
            factors: self
                .surfaces
                .iter()
                .map(|s| s.factors(band_count))
                .collect(),
            source,
            listener,
            max_bounces,
            max_length,
            images: Images {
                arrivals: Vec::new(),
                margin: vec![f64::INFINITY; band_count],
            },
        };
        search.explore(&mut Vec::new());
        search.images
    }

    /// Expected energy per traced band and output sample of the sound that
    /// quad `diffuse` scatters once (Lambert) on its way from `source` to
    /// `listener`, with no other reflection:
    /// `R s cos_in cos_out / (PI r_in^2 r_out^2) dA` per patch of the quad,
    /// summed over a `cells` x `cells` grid, at the sample of `r_in + r_out`.
    /// Diffuse arrivals have random phases, so these energies add.
    ///
    /// A leg entering a closed transmissive object carries its transmitted
    /// energy; a leg crossing any other quad is blocked. As the tracer
    /// counts interactions, the patch and every object the listener's leg
    /// enters spend one each, the leg to the source none, and paths over
    /// `max_bounces` are left out. Sound reflected specularly before or
    /// after the patch is not included.
    #[allow(clippy::too_many_arguments)]
    pub fn lambert_energy(
        &self,
        diffuse: usize,
        source: DVec3,
        listener: DVec3,
        max_bounces: u32,
        band_count: usize,
        sample_rate: u32,
        samples: usize,
        cells: usize,
    ) -> Vec<Vec<f64>> {
        let mean = |values: &[f32; BAND_COUNT], band: usize| {
            let octaves = octaves(band, band_count);
            let count = octaves.len() as f64;
            octaves.map(|octave| f64::from(values[octave])).sum::<f64>() / count
        };
        let quad = &self.quads[diffuse];
        let surface = &self.surfaces[quad.surface];
        // Merged per band as the tracer merges materials: R and s separately.
        let scattered: Vec<f64> = (0..band_count)
            .map(|band| (1.0 - mean(&surface.absorption, band)) * mean(&surface.scattering, band))
            .collect();
        let transmitted: Vec<Vec<f64>> = self
            .surfaces
            .iter()
            .map(|s| (0..band_count).map(|b| mean(&s.transmission, b)).collect())
            .collect();
        // Transmitted energy factor per band of a leg and the objects it
        // enters, or None when an opaque quad blocks it.
        let leg = |start: DVec3, end: DVec3| -> Option<(Vec<f64>, u32)> {
            let mut factor = vec![1.0; band_count];
            let mut entered = 0;
            for (index, other) in self.quads.iter().enumerate() {
                if index == diffuse {
                    continue;
                }
                let Some((_, signed)) = other.crossing(start, end) else {
                    continue;
                };
                if signed <= 0.0 {
                    continue;
                }
                if !(other.closed && self.surfaces[other.surface].transmits()) {
                    return None;
                }
                if (end - start).dot(other.normal()) < 0.0 {
                    entered += 1;
                    for (own, t) in factor.iter_mut().zip(&transmitted[other.surface]) {
                        *own *= t;
                    }
                }
            }
            Some((factor, entered))
        };

        let normal = quad.normal();
        let area = quad.u.length() * quad.v.length() / (cells * cells) as f64;
        let mut energy = vec![vec![0.0; samples]; band_count];
        for i in 0..cells {
            for j in 0..cells {
                let point = quad.corner
                    + quad.u * ((i as f64 + 0.5) / cells as f64)
                    + quad.v * ((j as f64 + 0.5) / cells as f64);
                let (to_source, to_listener) = (source - point, listener - point);
                let (r_in, r_out) = (to_source.length(), to_listener.length());
                let cos_in = to_source.dot(normal) / r_in;
                let cos_out = to_listener.dot(normal) / r_out;
                // Both ends on one side: the front of a closed object's face,
                // either side of an open quad.
                if cos_in * cos_out <= 0.0 || (quad.closed && cos_in < 0.0) {
                    continue;
                }
                let (Some((into, _)), Some((out, entered))) =
                    (leg(point, source), leg(listener, point))
                else {
                    continue;
                };
                if entered + 1 > max_bounces {
                    continue;
                }
                let sample =
                    ((r_in + r_out) / SPEED_OF_SOUND * f64::from(sample_rate)).round() as usize;
                if sample >= samples {
                    continue;
                }
                let geometry = (cos_in * cos_out).abs() / (PI * r_in * r_in * r_out * r_out) * area;
                for band in 0..band_count {
                    energy[band][sample] += scattered[band] * into[band] * out[band] * geometry;
                }
            }
        }
        energy
    }
}

/// State of one image search.
struct Search<'a> {
    layout: &'a Layout,
    factors: Vec<Factors>,
    source: DVec3,
    listener: DVec3,
    max_bounces: u32,
    max_length: f64,
    images: Images,
}

impl Search<'_> {
    fn explore(&mut self, sequence: &mut Vec<usize>) {
        self.evaluate(sequence);
        if sequence.len() as u32 >= self.max_bounces {
            return;
        }
        for quad in 0..self.layout.quads.len() {
            if sequence.last() == Some(&quad)
                || !self.layout.surfaces[self.layout.quads[quad].surface].reflects()
            {
                continue;
            }
            sequence.push(quad);
            self.explore(sequence);
            sequence.pop();
        }
    }

    /// Checks the path that reflects off `sequence` in order from the
    /// listener.
    fn evaluate(&mut self, sequence: &[usize]) {
        let quads = &self.layout.quads;
        let count = sequence.len();
        let mut images = vec![DVec3::ZERO; count];
        let mut image = self.source;
        for k in (0..count).rev() {
            image = quads[sequence[k]].mirror(image);
            images[k] = image;
        }
        let total = self
            .listener
            .distance(images.first().copied().unwrap_or(self.source));
        if total > self.max_length {
            return;
        }

        // Conditions as (signed distance to the boundary that decides them,
        // unfolded distance from the listener): the path is valid when all
        // are positive. Transmissive crossings do not decide validity but
        // change the amplitude, so they count with their absolute distance.
        let band_count = self.images.margin.len();
        let mut conditions: Vec<(f64, f64)> = Vec::new();
        let mut amplitude = vec![Complex::ONE; band_count];
        let multiply = |amplitude: &mut Vec<Complex>, factors: &[Complex]| {
            for (own, factor) in amplitude.iter_mut().zip(factors) {
                *own = *own * *factor;
            }
        };
        let mut interactions = count as u32;
        let mut start = self.listener;
        let mut start_quad = None;
        let mut travelled = 0.0;
        for k in 0..=count {
            let end_quad = (k < count).then(|| sequence[k]);
            let end = match end_quad {
                Some(index) => {
                    let quad = &quads[index];
                    let normal = quad.normal();
                    let toward = images[k] - start;
                    let denominator = toward.dot(normal);
                    if denominator.abs() < 1.0e-12 || (quad.closed && denominator > 0.0) {
                        return;
                    }
                    let t = (quad.corner - start).dot(normal) / denominator;
                    if !(t > 1.0e-9 && t < 1.0 - 1.0e-9) {
                        // A reflection point on the previous one's plane, as
                        // when a path runs into the line where two walls
                        // meet, sits on an edge: the exact answer is
                        // undefined there.
                        if t > -1.0e-6 && t < 1.0 + 1.0e-6 {
                            self.images.margin.fill(0.0);
                        }
                        return;
                    }
                    start + toward * t
                }
                None => self.source,
            };
            let segment = start.distance(end);
            for (index, quad) in quads.iter().enumerate() {
                if Some(index) == start_quad || Some(index) == end_quad {
                    continue;
                }
                let Some((t, signed)) = quad.crossing(start, end) else {
                    continue;
                };
                let at = travelled + t * segment;
                if quad.closed && self.layout.surfaces[quad.surface].transmits() {
                    conditions.push((signed.abs(), at));
                    if signed > 0.0 && (end - start).dot(quad.normal()) < 0.0 {
                        multiply(&mut amplitude, &self.factors[quad.surface].transmission);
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
                let quad = &quads[index];
                conditions.push((quad.signed_inside(end), travelled + segment));
                multiply(&mut amplitude, &self.factors[quad.surface].reflection);
            }
            travelled += segment;
            start = end;
            start_quad = end_quad;
        }
        if interactions > self.max_bounces {
            return;
        }

        let valid = conditions.iter().all(|&(signed, _)| signed > 0.0);
        for (band, margin) in self.images.margin.iter_mut().enumerate() {
            let wavelength = SPEED_OF_SOUND / band_center_hz(band, band_count);
            let radii = |&(signed, at): &(f64, f64)| {
                let fresnel = (wavelength * at * (total - at) / total).max(0.0).sqrt();
                if fresnel > 0.0 {
                    signed.abs() / fresnel
                } else {
                    f64::INFINITY
                }
            };
            let path_margin = if valid {
                conditions.iter().map(radii).fold(f64::INFINITY, f64::min)
            } else {
                // How far the furthest violated condition is from flipping.
                conditions
                    .iter()
                    .filter(|c| c.0 <= 0.0)
                    .map(radii)
                    .fold(0.0, f64::max)
            };
            *margin = margin.min(path_margin);
        }
        if valid {
            self.images.arrivals.push(Image {
                length: total,
                amplitude: amplitude
                    .into_iter()
                    .map(|value| value * (1.0 / total))
                    .collect(),
                reflections: count,
            });
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/reference/geometric.rs"]
mod tests;
