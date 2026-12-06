//! The editable room: two halves joined by a doorway in a divider, with a
//! material chosen per surface and parts that can be left out.
//!
//! Every part is a closed box wound outward, so any material, transmissive
//! ones included, fits any surface. Boxes touch but never overlap, so a ray
//! inside one box is never inside another.
use glam::{Mat4, Vec3, vec3};
use sound_engine::scene::{
    Complex, DiffractionEdge, Material, MaterialId, MeshAsset, SceneDescription, SceneObject,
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

/// Names of the materials every surface can take, indexed as [`material`].
/// The first five are opaque; the rest are the engine's transmissive presets.
pub(crate) const MATERIALS: [&str; 11] = [
    "Generic (absorption 0.18)",
    "Rigid",
    "Wood",
    "Carpet",
    "Absorbing panel",
    "Concrete block",
    "Drywall",
    "Solid door",
    "Hollow door",
    "Single glazing",
    "Double glazing",
];

/// Builds material `index` of [`MATERIALS`] with `id`. The opaque
/// absorption values, from 62.5 Hz to 8 kHz, are typical figures rounded
/// from common absorption tables.
pub(crate) fn material(index: usize, id: MaterialId) -> Material {
    let scattering = [0.1; 8];
    match index {
        0 => opaque(id, [0.18; 8], [0.12; 8]),
        1 => opaque(id, [0.0; 8], [0.0; 8]),
        2 => opaque(
            id,
            [0.40, 0.30, 0.20, 0.17, 0.15, 0.10, 0.10, 0.10],
            scattering,
        ),
        3 => opaque(
            id,
            [0.02, 0.02, 0.06, 0.14, 0.37, 0.60, 0.65, 0.65],
            scattering,
        ),
        4 => opaque(
            id,
            [0.10, 0.25, 0.70, 0.95, 0.95, 0.90, 0.90, 0.85],
            scattering,
        ),
        5 => Material::concrete_block_wall(id),
        6 => Material::drywall_wall(id),
        7 => Material::solid_wood_door(id),
        8 => Material::hollow_wood_door(id),
        9 => Material::single_glazed_window(id),
        _ => Material::double_glazed_window(id),
    }
}

/// An opaque surface reflecting `sqrt(1 - absorption)` per band without a
/// phase change, as absorption tables give no phase.
fn opaque(id: MaterialId, absorption: [f32; 8], scattering: [f32; 8]) -> Material {
    Material {
        id,
        reflection: absorption.map(|a| Complex::real((1.0 - a).sqrt())),
        transmission: [Complex::ZERO; 8],
        scattering,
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
    /// Index into [`MATERIALS`] per surface, in [`Surface::ALL`] order.
    pub materials: [usize; 5],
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
            materials: [0, 0, 0, 6, 8],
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
                .push(material(self.materials[surface as usize], id));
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
