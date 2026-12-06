use super::*;
use crate::scene::Complex;
use std::mem::{align_of, size_of};

#[test]
fn uploaded_material_keeps_its_factors_and_clamped_scattering() {
    let scattering = [0.0, 0.4, 1.0, 1.5, -0.1, 0.2, 0.5, 0.9];
    let material = Material {
        id: 1,
        reflection: std::array::from_fn(|band| Complex::new(band as f32, 0.5)),
        transmission: std::array::from_fn(|band| Complex::new(0.1, -(band as f32))),
        scattering,
    };
    let gpu = GpuMaterial::from(&material);
    for (band, value) in scattering.iter().enumerate() {
        assert_eq!(gpu.scattering[band], value.clamp(0.0, 1.0));
        assert_eq!(gpu.reflection_re[band], band as f32);
        assert_eq!(gpu.reflection_im[band], 0.5);
        assert_eq!(gpu.transmission_re[band], 0.1);
        assert_eq!(gpu.transmission_im[band], -(band as f32));
    }
}

#[test]
fn material_gpu_record_matches_std430_layout() {
    // Read as five float[8] by OctaveMaterial: scattering, then the real and
    // imaginary parts of the reflection and transmission factors.
    assert_eq!(size_of::<GpuMaterial>(), 160);
    assert_eq!(align_of::<GpuMaterial>(), 4);
    assert_eq!(std::mem::offset_of!(GpuMaterial, reflection_re), 32);
    assert_eq!(std::mem::offset_of!(GpuMaterial, reflection_im), 64);
    assert_eq!(std::mem::offset_of!(GpuMaterial, transmission_re), 96);
    assert_eq!(std::mem::offset_of!(GpuMaterial, transmission_im), 128);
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
