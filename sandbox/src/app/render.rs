//! Drawing the room, its diffraction edges and the sources.
use super::camera::vector;
use glam::{Vec3, vec3};
use raylib::prelude::*;
use sound_engine::scene::{DiffractionEdge, SceneDescription};

/// Shades told apart by material id, so neighbouring surfaces of different
/// materials read as different.
const PALETTE: [Color; 6] = [
    Color::new(164, 177, 186, 255),
    Color::new(150, 128, 104, 255),
    Color::new(112, 140, 160, 255),
    Color::new(170, 160, 120, 255),
    Color::new(128, 150, 128, 255),
    Color::new(160, 120, 140, 255),
];

/// A triangle in world meters and its base color.
pub(super) type Shaded = ([Vec3; 3], Color);

/// World-space triangles of every active object, colored by material.
pub(super) fn triangles(description: &SceneDescription) -> Vec<Shaded> {
    let mut triangles = Vec::new();
    for object in description.objects.iter().filter(|object| object.active) {
        let Some(mesh) = description.meshes.iter().find(|m| m.id == object.mesh_id) else {
            continue;
        };
        let color = PALETTE[object.material_id as usize % PALETTE.len()];
        let corner = |index: usize| object.transform.transform_point3(mesh.vertices[index]);
        let indices: Vec<usize> = if mesh.indices.is_empty() {
            (0..mesh.vertices.len() / 3 * 3).collect()
        } else {
            mesh.indices.iter().map(|&i| i as usize).collect()
        };
        for t in indices.chunks_exact(3) {
            triangles.push(([corner(t[0]), corner(t[1]), corner(t[2])], color));
        }
    }
    triangles
}

/// Draws the room's triangles lit from a fixed direction.
pub(super) fn draw_room(d: &mut impl RaylibDraw3D, triangles: &[Shaded]) {
    for &([a, b, c], color) in triangles {
        let normal = (b - a).cross(c - a).normalize_or_zero();
        // Thin screens have no back faces; shade each side with its own normal.
        d.draw_triangle3D(vector(a), vector(b), vector(c), lit(normal, color));
        d.draw_triangle3D(vector(c), vector(b), vector(a), lit(-normal, color));
    }
}

fn lit(normal: Vec3, base: Color) -> Color {
    // A fixed world-space light tells wall orientations apart; ambient fill
    // keeps enclosed and back-facing surfaces visible without shadows.
    let toward_light = vec3(-0.45, 0.82, 0.35).normalize();
    let brightness = 0.38 + 0.52 * normal.dot(toward_light).max(0.0) + 0.05 * (normal.y + 1.0);
    let scale = |channel: u8| (f32::from(channel) * brightness) as u8;
    Color::new(scale(base.r), scale(base.g), scale(base.b), base.a)
}

/// Draws each edge and the strip its diffraction is gathered over.
pub(super) fn draw_edges(d: &mut impl RaylibDraw3D, edges: &[DiffractionEdge]) {
    for edge in edges {
        let reach = edge.bisector_dir.normalize_or_zero() * edge.diffraction_radius;
        d.draw_line_3D(vector(edge.start), vector(edge.end), Color::YELLOW);
        for fraction in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let near = edge.start.lerp(edge.end, fraction);
            d.draw_line_3D(vector(near), vector(near + reach), Color::SKYBLUE);
        }
        d.draw_line_3D(
            vector(edge.start + reach),
            vector(edge.end + reach),
            Color::SKYBLUE,
        );
    }
}

/// Draws every source, the selected one larger and in another color.
pub(super) fn draw_sources(d: &mut impl RaylibDraw3D, sources: &[Vec3], selected: usize) {
    for (index, &source) in sources.iter().enumerate() {
        let (radius, color) = if index == selected {
            (0.18, Color::GOLD)
        } else {
            (0.12, Color::GREEN)
        };
        d.draw_sphere(vector(source), radius, color);
        d.draw_sphere_wires(vector(source), radius, 8, 8, Color::WHITE);
    }
}
