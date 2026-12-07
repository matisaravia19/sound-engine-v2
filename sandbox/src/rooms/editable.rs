//! The editable room: two halves joined by a doorway in a divider, with
//! acoustic parameters set per surface and parts that can be left out.
//!
//! Every part is a closed box wound outward, so any material, transmissive
//! ones included, fits any surface. Boxes touch but never overlap, so a ray
//! inside one box is never inside another.
use glam::{Mat4, Vec3, vec3};
use sound_engine::scene::{
    BAND_COUNT, Complex, DiffractionEdge, Material, MaterialId, MeshAsset, SceneDescription,
    SceneObject,
};

const HALF_X: f32 = 8.0;
const HALF_Z: f32 = 5.0;
const HEIGHT: f32 = 3.0;
const WALL_THICKNESS: f32 = 0.25;
const SLAB_THICKNESS: f32 = 0.2;
const DOOR_HALF_WIDTH: f32 = 1.0;
/// Ear height of the starting listener and source, in meters.
const EAR_HEIGHT: f32 = 1.2;

/// Surfaces that take their own material, in object-id order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Surface {
    Floor,
    Ceiling,
    Walls,
    Divider,
    Door,
}

impl Surface {
    /// Every surface, in object-id order.
    pub(crate) const ALL: [Surface; 5] = [
        Surface::Floor,
        Surface::Ceiling,
        Surface::Walls,
        Surface::Divider,
        Surface::Door,
    ];

    /// Name shown in the panel.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Surface::Floor => "Floor",
            Surface::Ceiling => "Ceiling",
            Surface::Walls => "Walls",
            Surface::Divider => "Divider",
            Surface::Door => "Door",
        }
    }

    /// Mesh, material and object id of the surface.
    fn id(self) -> u32 {
        self as u32 + 1
    }
}

/// Acoustic parameters of one surface, the same in every octave band.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct SurfaceMaterial {
    /// Share of the arriving energy that does not come back, what passes
    /// through included, as absorption tables count it.
    pub absorption: f32,
    /// Share of the arriving energy let through, at most `absorption`.
    pub transmission: f32,
    /// Share of the reflected energy that leaves diffusely.
    pub scattering: f32,
    /// Phase of the reflection, in degrees.
    pub reflection_phase: f32,
    /// Phase of the transmission, in degrees.
    pub transmission_phase: f32,
}

impl SurfaceMaterial {
    /// A surface that lets nothing through and reflects without a phase
    /// change.
    const fn opaque(absorption: f32, scattering: f32) -> Self {
        Self {
            absorption,
            transmission: 0.0,
            scattering,
            reflection_phase: 0.0,
            transmission_phase: 0.0,
        }
    }

    /// A surface that lets `transmission` through a quarter period behind
    /// its reflection, which keeps it passive for any shares.
    const fn divider(absorption: f32, transmission: f32, scattering: f32) -> Self {
        Self {
            absorption,
            transmission,
            scattering,
            reflection_phase: 0.0,
            transmission_phase: -90.0,
        }
    }

    /// The engine material with `id`: reflection `sqrt(1 - absorption)` and
    /// transmission `sqrt(transmission)` at their phases.
    pub(crate) fn material(&self, id: MaterialId) -> Material {
        let reflection = Complex::from_polar(
            (1.0 - self.absorption).max(0.0).sqrt(),
            self.reflection_phase.to_radians(),
        );
        let transmission = Complex::from_polar(
            self.transmission.max(0.0).sqrt(),
            self.transmission_phase.to_radians(),
        );
        Material {
            id,
            reflection: [reflection; BAND_COUNT],
            transmission: [transmission; BAND_COUNT],
            scattering: [self.scattering; BAND_COUNT],
        }
    }
}

/// Settings of the editable room; every field maps to one panel control.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct EditableRoom {
    /// Includes the ceiling.
    pub ceiling: bool,
    /// Includes the four enclosing walls.
    pub walls: bool,
    /// Includes the divider between the two halves.
    pub divider: bool,
    /// Fills the doorway with the door; it is open otherwise.
    pub door_closed: bool,
    /// Gives the open doorway's jambs diffraction edges.
    pub diffraction: bool,
    /// Parameters per surface, in [`Surface::ALL`] order.
    pub materials: [SurfaceMaterial; 5],
    /// Strip width of the doorway edges, in meters.
    pub diffraction_radius: f32,
}

impl EditableRoom {
    /// The starting room: walls, an open doorway with diffraction, no ceiling.
    pub(crate) fn new(diffraction_radius: f32) -> Self {
        Self {
            ceiling: false,
            walls: true,
            divider: true,
            door_closed: false,
            diffraction: true,
            // Room surfaces of a common absorption, a divider that lets
            // through 1 % (20 dB) and a door that lets through 5 % (13 dB).
            materials: [
                SurfaceMaterial::opaque(0.18, 0.12),
                SurfaceMaterial::opaque(0.18, 0.12),
                SurfaceMaterial::opaque(0.18, 0.12),
                SurfaceMaterial::divider(0.05, 0.01, 0.1),
                SurfaceMaterial::divider(0.1, 0.05, 0.1),
            ],
            diffraction_radius,
        }
    }

    /// Listener and source to start from: one in each half, facing the doorway.
    pub(crate) fn start(&self) -> (Vec3, Vec3) {
        (vec3(4.5, EAR_HEIGHT, 0.0), vec3(-4.5, EAR_HEIGHT, 0.0))
    }

    /// The acoustic scene: one object per included surface.
    pub(crate) fn description(&self) -> SceneDescription {
        let mut scene = SceneDescription::default();
        for surface in Surface::ALL {
            let boxes = self.boxes(surface);
            if boxes.is_empty() {
                continue;
            }
            let id = surface.id();
            let mut vertices = Vec::new();
            for (min, max) in boxes {
                vertices.extend(closed_box(min, max));
            }
            scene.meshes.push(MeshAsset {
                id,
                vertices,
                indices: Vec::new(),
            });
            scene
                .materials
                .push(self.materials[surface as usize].material(id));
            scene.objects.push(SceneObject {
                id,
                mesh_id: id,
                material_id: id,
                transform: Mat4::IDENTITY,
                active: true,
            });
        }
        if self.divider && !self.door_closed && self.diffraction {
            scene.diffraction_edges = doorway_edges(self.diffraction_radius);
        }
        scene
    }

    /// The boxes of `surface`, as minimum and maximum corners.
    fn boxes(&self, surface: Surface) -> Vec<(Vec3, Vec3)> {
        let (t, h) = (WALL_THICKNESS * 0.5, HEIGHT);
        match surface {
            Surface::Floor => vec![(
                vec3(-HALF_X, -SLAB_THICKNESS, -HALF_Z),
                vec3(HALF_X, 0.0, HALF_Z),
            )],
            Surface::Ceiling if self.ceiling => vec![(
                vec3(-HALF_X, h, -HALF_Z),
                vec3(HALF_X, h + SLAB_THICKNESS, HALF_Z),
            )],
            // The long walls run past the corners; the short ones stop at
            // their faces, so the corners do not overlap.
            Surface::Walls if self.walls => vec![
                (
                    vec3(-HALF_X - t, 0.0, -HALF_Z - t),
                    vec3(HALF_X + t, h, -HALF_Z + t),
                ),
                (
                    vec3(-HALF_X - t, 0.0, HALF_Z - t),
                    vec3(HALF_X + t, h, HALF_Z + t),
                ),
                (
                    vec3(-HALF_X - t, 0.0, -HALF_Z + t),
                    vec3(-HALF_X + t, h, HALF_Z - t),
                ),
                (
                    vec3(HALF_X - t, 0.0, -HALF_Z + t),
                    vec3(HALF_X + t, h, HALF_Z - t),
                ),
            ],
            Surface::Divider if self.divider => vec![
                (vec3(-t, 0.0, -HALF_Z + t), vec3(t, h, -DOOR_HALF_WIDTH)),
                (vec3(-t, 0.0, DOOR_HALF_WIDTH), vec3(t, h, HALF_Z - t)),
            ],
            Surface::Door if self.divider && self.door_closed => {
                vec![(vec3(-t, 0.0, -DOOR_HALF_WIDTH), vec3(t, h, DOOR_HALF_WIDTH))]
            }
            _ => Vec::new(),
        }
    }
}

/// The four vertical jamb edges of the open doorway, each a right-angle
/// wedge whose bisector points into the room it faces.
fn doorway_edges(radius: f32) -> Vec<DiffractionEdge> {
    let t = WALL_THICKNESS * 0.5;
    let diagonal = std::f32::consts::FRAC_1_SQRT_2;
    [(-t, -1.0), (t, -1.0), (-t, 1.0), (t, 1.0)]
        .into_iter()
        .enumerate()
        .map(|(index, (x, side))| DiffractionEdge {
            id: index as u32 + 1,
            start: vec3(x, 0.0, side * DOOR_HALF_WIDTH),
            end: vec3(x, HEIGHT, side * DOOR_HALF_WIDTH),
            bisector_dir: vec3(x.signum() * diagonal, 0.0, -side * diagonal),
            edge_angle_radians: 1.5 * std::f32::consts::PI,
            diffraction_radius: radius,
        })
        .collect()
}

/// Unindexed triangles of an axis-aligned box, counter-clockwise seen from
/// outside, as transmission requires.
fn closed_box(min: Vec3, max: Vec3) -> Vec<Vec3> {
    let corner = |x: bool, y: bool, z: bool| {
        vec3(
            if x {
                max.x
            } else {
                min.x
            },
            if y {
                max.y
            } else {
                min.y
            },
            if z {
                max.z
            } else {
                min.z
            },
        )
    };
    let faces = [
        // +Z, -Z, -X, +X, +Y, -Y.
        [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
        [(1, 0, 0), (0, 0, 0), (0, 1, 0), (1, 1, 0)],
        [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],
        [(1, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1)],
        [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)],
        [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
    ];
    let mut vertices = Vec::with_capacity(36);
    for face in faces {
        let [a, b, c, d] = face.map(|(x, y, z)| corner(x == 1, y == 1, z == 1));
        vertices.extend([a, b, c, a, c, d]);
    }
    vertices
}

#[cfg(test)]
#[path = "../../tests/unit/rooms/editable.rs"]
mod tests;
