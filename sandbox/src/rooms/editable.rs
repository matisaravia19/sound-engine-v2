//! The editable room: two halves joined by a doorway in a divider, with a
//! material chosen per surface and parts that can be left out.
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

/// Names of the materials every surface can take, indexed as [`material`].
pub(crate) const MATERIALS: [&str; 10] = [
    "Generic",
    "Mirror",
    "Anechoic",
    "Transparent",
    "Half through",
    "Bass through",
    "Treble through",
    "Bass absorber",
    "Diffuse mirror",
    "Inverting mirror",
];

/// Builds material `index` of [`MATERIALS`] with `id`. They are made up to
/// show one effect each, not taken from real surfaces. Whatever passes
/// through lags a quarter period behind the reflection, which keeps every
/// material passive.
pub(crate) fn material(index: usize, id: MaterialId) -> Material {
    // Share of the energy let through, per band from 62.5 Hz to 8 kHz.
    let bass = [1.0, 0.9, 0.6, 0.3, 0.1, 0.0, 0.0, 0.0];
    let treble = [0.0, 0.0, 0.0, 0.1, 0.3, 0.6, 0.9, 1.0];
    match index {
        // Some absorption and scattering, as in an ordinary room.
        0 => from_shares(id, [1.0 - 0.18; BAND_COUNT], [0.0; BAND_COUNT], 0.12),
        1 => from_shares(id, [1.0; BAND_COUNT], [0.0; BAND_COUNT], 0.0),
        2 => from_shares(id, [0.0; BAND_COUNT], [0.0; BAND_COUNT], 0.0),
        3 => from_shares(id, [0.0; BAND_COUNT], [1.0; BAND_COUNT], 0.0),
        4 => from_shares(id, [0.5; BAND_COUNT], [0.5; BAND_COUNT], 0.0),
        // Reflect what they do not let through.
        5 => from_shares(id, bass.map(|t| 1.0 - t), bass, 0.0),
        6 => from_shares(id, treble.map(|t| 1.0 - t), treble, 0.0),
        // Absorbs the low bands, reflects the high ones.
        7 => from_shares(id, treble, [0.0; BAND_COUNT], 0.0),
        8 => from_shares(id, [1.0; BAND_COUNT], [0.0; BAND_COUNT], 1.0),
        _ => Material {
            reflection: [Complex::real(-1.0); BAND_COUNT],
            ..from_shares(id, [1.0; BAND_COUNT], [0.0; BAND_COUNT], 0.0)
        },
    }
}

/// A material that reflects the energy share `reflected` and lets
/// `transmitted` through per band, a quarter period behind, absorbing the
/// rest; `scattering` of the reflection leaves diffusely.
fn from_shares(
    id: MaterialId,
    reflected: [f32; BAND_COUNT],
    transmitted: [f32; BAND_COUNT],
    scattering: f32,
) -> Material {
    Material {
        id,
        reflection: reflected.map(|share| Complex::real(share.sqrt())),
        transmission: transmitted.map(|share| Complex::new(0.0, -share.sqrt())),
        scattering: [scattering; BAND_COUNT],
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
            materials: [0, 0, 0, 5, 4],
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
