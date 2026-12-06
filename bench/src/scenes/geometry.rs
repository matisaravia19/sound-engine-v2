//! Shared planar geometry for acoustic validation scenes.
use glam::{Mat4, Vec3, vec3};
use sound_engine::scene::{Complex, Material, MeshAsset, SceneDescription, SceneObject};

/// Provides a geometry-free direct-path control.
pub fn empty_scene() -> SceneDescription {
    SceneDescription::default()
}

/// Builds six enclosing planes with one real reflection factor.
pub fn shoebox_scene(size: Vec3, reflection: f32) -> SceneDescription {
    scene_from_walls(
        vec![
            quad_x(0.0, 0.0, size.y, 0.0, size.z),
            quad_x(size.x, 0.0, size.y, 0.0, size.z),
            quad_y(0.0, 0.0, size.x, 0.0, size.z),
            quad_y(size.y, 0.0, size.x, 0.0, size.z),
            quad_z(0.0, 0.0, size.x, 0.0, size.y),
            quad_z(size.z, 0.0, size.x, 0.0, size.y),
        ],
        reflection,
    )
}

/// Packs triangle lists into one owned mesh and one opaque, smooth material
/// with the same real `reflection` factor in every band: one is rigid, zero
/// absorbs everything.
pub fn scene_from_walls(walls: Vec<Vec<Vec3>>, reflection: f32) -> SceneDescription {
    let mut vertices = Vec::new();
    for wall in walls {
        vertices.extend(wall);
    }
    SceneDescription {
        meshes: vec![MeshAsset {
            id: 1,
            vertices,
            indices: Vec::new(),
        }],
        materials: vec![Material {
            id: 1,
            reflection: [Complex::real(reflection); 8],
            transmission: [Complex::ZERO; 8],
            scattering: [0.0; 8],
        }],
        objects: vec![SceneObject {
            id: 1,
            mesh_id: 1,
            material_id: 1,
            transform: Mat4::IDENTITY,
            active: true,
        }],
        diffraction_edges: Vec::new(),
    }
}

/// Triangulates an axis-aligned rectangle at constant X.
pub fn quad_x(x: f32, y0: f32, y1: f32, z0: f32, z1: f32) -> Vec<Vec3> {
    quad(
        vec3(x, y0, z0),
        vec3(x, y1, z0),
        vec3(x, y1, z1),
        vec3(x, y0, z1),
    )
}

/// Triangulates an axis-aligned rectangle at constant Y.
pub fn quad_y(y: f32, x0: f32, x1: f32, z0: f32, z1: f32) -> Vec<Vec3> {
    quad(
        vec3(x0, y, z0),
        vec3(x1, y, z0),
        vec3(x1, y, z1),
        vec3(x0, y, z1),
    )
}

/// Triangulates an axis-aligned rectangle at constant Z.
pub fn quad_z(z: f32, x0: f32, x1: f32, y0: f32, y1: f32) -> Vec<Vec3> {
    quad(
        vec3(x0, y0, z),
        vec3(x1, y0, z),
        vec3(x1, y1, z),
        vec3(x0, y1, z),
    )
}

/// Triangulates an ordered quadrilateral with a shared diagonal.
pub fn quad(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> Vec<Vec3> {
    vec![a, b, c, a, c, d]
}
