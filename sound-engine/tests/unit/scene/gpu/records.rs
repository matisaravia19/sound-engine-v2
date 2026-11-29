use super::*;
use std::mem::{align_of, size_of};

#[test]
fn uploaded_material_keeps_clamped_energy_fractions() {
    let absorption = [0.0, 0.2, 1.0, -0.5, 0.05, 0.1, 0.3, 0.6];
    let scattering = [0.0, 0.4, 1.0, 1.5, -0.1, 0.2, 0.5, 0.9];
    let material = Material {
        id: 1,
        absorption,
        scattering,
        transmission: scattering,
        transmission_phase: [0.0; 8],
        reflection_phase: [0.0; 8],
        roughness: 0.2,
    };
    let gpu = GpuMaterial::from(&material);
    for band in 0..BAND_COUNT {
        let reflection = 1.0 - absorption[band].clamp(0.0, 1.0);
        assert!((gpu.reflection[band] - reflection).abs() < 1e-6);
        assert!((gpu.scattering[band] - scattering[band].clamp(0.0, 1.0)).abs() < 1e-6);
        assert!((gpu.transmission[band] - scattering[band].clamp(0.0, 1.0)).abs() < 1e-6);
    }
}

#[test]
fn material_gpu_record_matches_std430_layout() {
    // Read as ten vec4 by SceneMaterial: reflection bands 0-3, 4-7, then
    // scattering, transmission, transmission phase and reflection phase.
    assert_eq!(size_of::<GpuMaterial>(), 160);
    assert_eq!(align_of::<GpuMaterial>(), 4);
    assert_eq!(std::mem::offset_of!(GpuMaterial, scattering), 32);
    assert_eq!(std::mem::offset_of!(GpuMaterial, transmission), 64);
    assert_eq!(std::mem::offset_of!(GpuMaterial, transmission_phase), 96);
    assert_eq!(std::mem::offset_of!(GpuMaterial, reflection_phase), 128);
}

#[test]
fn diffraction_edge_gpu_record_matches_std430_layout() {
    assert_eq!(size_of::<GpuDiffractionEdge>(), 80);
    assert_eq!(align_of::<GpuDiffractionEdge>(), 4);
    assert_eq!(std::mem::offset_of!(GpuDiffractionEdge, end), 16);
    assert_eq!(std::mem::offset_of!(GpuDiffractionEdge, edge_dir), 32);
    assert_eq!(std::mem::offset_of!(GpuDiffractionEdge, bisector_dir), 48);
    assert_eq!(
        std::mem::offset_of!(GpuDiffractionEdge, positive_plane_normal),
        64
    );
}

#[test]
fn object_gpu_record_matches_std430_layout_and_optional_index_address() {
    assert_eq!(size_of::<GpuObject>(), 96);
    assert_eq!(std::mem::offset_of!(GpuObject, vertex_address), 16);
    assert_eq!(std::mem::offset_of!(GpuObject, index_address), 24);
    assert_eq!(std::mem::offset_of!(GpuObject, object_to_world), 32);
    let transform = Mat4::from_translation(Vec3::new(2.0, 3.0, 4.0));
    for index_address in [None, Some(0x2000)] {
        let object = GpuObject::new(7, 0x1000, index_address, transform);
        assert_eq!(object.material_index, 7);
        assert_eq!(object.vertex_address, 0x1000);
        assert_eq!(object.object_to_world, transform.to_cols_array_2d());
        assert_eq!(object._pad, [0; 2]);
        assert_eq!(
            (object.indexed, object.index_address),
            if index_address.is_some() {
                (1, 0x2000)
            } else {
                (0, 0)
            }
        );
    }
}

#[test]
fn derives_the_strip_frame_for_an_exterior_corner() {
    let gpu_edge = GpuDiffractionEdge::from(&test_edge());
    assert_eq!(Vec3::from_array(gpu_edge.positive_plane_normal), Vec3::Z);
    assert_eq!(Vec3::from_array(gpu_edge.bisector_dir), Vec3::X);
    assert_eq!(Vec3::from_array(gpu_edge.edge_dir), Vec3::Y);
    assert_eq!(gpu_edge.edge_length, 1.0);
}

#[test]
fn diffraction_bounds_include_the_rotated_strip_and_plane_thickness() {
    let edge = DiffractionEdge {
        start: Vec3::new(1.0, 2.0, 3.0),
        end: Vec3::new(3.0, 4.0, 3.0),
        bisector_dir: Vec3::Z,
        ..test_edge()
    };
    let bounds = GpuDiffractionEdge::from(&edge).bounds();
    let thickness = 0.001 * std::f32::consts::FRAC_1_SQRT_2;
    assert!((bounds.min - Vec3::new(1.0 - thickness, 2.0 - thickness, 2.5)).length() < 1e-6);
    assert!((bounds.max - Vec3::new(3.0 + thickness, 4.0 + thickness, 3.5)).length() < 1e-6);
}

fn test_edge() -> DiffractionEdge {
    DiffractionEdge {
        id: 1,
        start: Vec3::ZERO,
        end: Vec3::Y,
        bisector_dir: Vec3::X,
        edge_angle_radians: 1.5 * std::f32::consts::PI,
        diffraction_radius: 0.5,
    }
}
