use super::*;
use sound_engine::scene::SceneManager;

#[test]
fn every_setting_and_passive_surface_gives_a_valid_scene() {
    let base = EditableRoom::new(1.25);
    for bits in 0..32 {
        let room = EditableRoom {
            ceiling: bits & 1 != 0,
            walls: bits & 2 != 0,
            divider: bits & 4 != 0,
            door_closed: bits & 8 != 0,
            diffraction: bits & 16 != 0,
            ..base
        };
        SceneManager::new().load(room.description()).unwrap();
    }
    // Extreme shares at any phases a quarter period apart stay passive.
    for (absorption, transmission, scattering) in
        [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.5, 0.5, 0.3)]
    {
        for phase in [-180.0, -45.0, 0.0, 90.0] {
            let surface = SurfaceMaterial {
                absorption,
                transmission,
                scattering,
                reflection_phase: phase,
                transmission_phase: phase - 90.0,
            };
            let room = EditableRoom {
                ceiling: true,
                door_closed: true,
                materials: [surface; 5],
                ..base
            };
            SceneManager::new().load(room.description()).unwrap();
        }
    }
}

#[test]
fn the_doorway_diffracts_only_when_open() {
    let open = EditableRoom::new(1.25);
    assert_eq!(open.description().diffraction_edges.len(), 4);
    for closed in [
        EditableRoom {
            door_closed: true,
            ..open
        },
        EditableRoom {
            divider: false,
            ..open
        },
        EditableRoom {
            diffraction: false,
            ..open
        },
    ] {
        assert!(closed.description().diffraction_edges.is_empty());
    }
}

#[test]
fn boxes_are_closed_and_wound_outward() {
    let vertices = closed_box(Vec3::ZERO, Vec3::ONE);
    let center = Vec3::splat(0.5);
    for triangle in vertices.chunks_exact(3) {
        let normal = (triangle[1] - triangle[0]).cross(triangle[2] - triangle[0]);
        assert!(normal.dot(triangle[0] - center) > 0.0);
    }
    // Divergence theorem: outward faces enclose the unit volume.
    let volume: f32 = vertices
        .chunks_exact(3)
        .map(|t| t[0].dot(t[1].cross(t[2])) / 6.0)
        .sum();
    assert!((volume - 1.0).abs() < 1.0e-6);
}
