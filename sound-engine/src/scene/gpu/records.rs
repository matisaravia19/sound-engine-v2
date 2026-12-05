//! Host records for the scene shader interface, with CPU-only material and edge conversion.

use crate::gpu::rt::RtAabbSpec;
use crate::scene::{BAND_COUNT, DiffractionEdge, Material};
use glam::{Mat4, Vec3};

/// Per-octave energy coefficients and phases matching `OctaveMaterial` in the
/// acoustic shaders, which merge them into the traced bands when they read
/// them. The shaders take the square root of each energy fraction as a
/// pressure factor.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
pub(super) struct GpuMaterial {
    /// Reflected energy fraction per band, `1 - absorption`.
    pub(super) reflection: [f32; BAND_COUNT],
    /// Fraction of reflected energy scattered diffusely, per band.
    pub(super) scattering: [f32; BAND_COUNT],
    /// Energy fraction transmitted on entering the object, per band.
    pub(super) transmission: [f32; BAND_COUNT],
    /// Phase in radians gained by the transmitted pressure, per band.
    pub(super) transmission_phase: [f32; BAND_COUNT],
    /// Phase in radians gained by specularly reflected pressure, per band.
    pub(super) reflection_phase: [f32; BAND_COUNT],
}

impl From<&Material> for GpuMaterial {
    /// Clamps the authored energy fractions to `[0, 1]`.
    fn from(material: &Material) -> Self {
        Self {
            reflection: material.absorption.map(|value| 1.0 - value.clamp(0.0, 1.0)),
            scattering: material.scattering.map(|value| value.clamp(0.0, 1.0)),
            transmission: material.transmission.map(|value| value.clamp(0.0, 1.0)),
            transmission_phase: material.transmission_phase,
            reflection_phase: material.reflection_phase,
        }
    }
}

/// Object-table entry matching `SceneObject` in the surface closest-hit shader.
/// The scene owner must retain the buffers behind these borrowed device addresses.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
pub(super) struct GpuObject {
    /// Index into the compact material table, independent of the authored material ID.
    pub(super) material_index: u32,
    /// Nonzero when triangle vertices are selected through the index buffer.
    pub(super) indexed: u32,
    _pad: [u32; 2],
    /// Address of tightly packed three-float vertex positions.
    pub(super) vertex_address: u64,
    /// Address of 32-bit triangle indices, or zero for non-indexed meshes.
    pub(super) index_address: u64,
    /// Column-major transform used to reconstruct world-space surface normals.
    pub(super) object_to_world: [[f32; 4]; 4],
}

impl GpuObject {
    /// Encodes uploaded geometry addresses and initializes shader alignment padding.
    pub(super) fn new(
        material_index: u32,
        vertex_address: u64,
        index_address: Option<u64>,
        object_to_world: Mat4,
    ) -> Self {
        Self {
            material_index,
            indexed: u32::from(index_address.is_some()),
            _pad: [0; 2],
            vertex_address,
            index_address: index_address.unwrap_or(0),
            object_to_world: object_to_world.to_cols_array_2d(),
        }
    }
}

/// Wedge geometry matching `DiffractionEdge` in the acoustic shaders.
/// Derived directions are precomputed from the validated authored edge before upload.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
pub(super) struct GpuDiffractionEdge {
    start: [f32; 3],
    /// Half-width in meters of the procedural diffraction strip.
    pub(super) diffraction_radius: f32,
    end: [f32; 3],
    edge_length: f32,
    edge_dir: [f32; 3],
    /// Exterior (air) wedge angle; PI or less marks a flat proxy without a shadow.
    edge_angle_radians: f32,
    /// Unit exterior bisector, perpendicular to the edge; the strip extends along it.
    bisector_dir: [f32; 3],
    // std430 keeps each following vec3 aligned to a 16-byte boundary.
    _pad0: f32,
    /// Strip plane normal, the bisector crossed with the edge direction.
    positive_plane_normal: [f32; 3],
    _pad1: f32,
}

impl From<&DiffractionEdge> for GpuDiffractionEdge {
    /// Precomputes shader directions from a validated finite edge and zeroes padding.
    fn from(edge: &DiffractionEdge) -> Self {
        let edge_vector = edge.end - edge.start;
        let edge_length = edge_vector.length();
        let edge_dir = edge_vector / edge_length;
        let bisector_dir =
            (edge.bisector_dir - edge_dir * edge.bisector_dir.dot(edge_dir)).normalize();
        let positive_plane_normal = bisector_dir.cross(edge_dir).normalize();

        Self {
            start: edge.start.to_array(),
            diffraction_radius: edge.diffraction_radius,
            end: edge.end.to_array(),
            edge_length,
            edge_dir: edge_dir.to_array(),
            edge_angle_radians: edge.edge_angle_radians,
            bisector_dir: bisector_dir.to_array(),
            _pad0: 0.0,
            positive_plane_normal: positive_plane_normal.to_array(),
            _pad1: 0.0,
        }
    }
}

impl GpuDiffractionEdge {
    /// Encloses the virtual strip with enough thickness for procedural ray traversal.
    pub(super) fn bounds(&self) -> RtAabbSpec {
        let radial = Vec3::from_array(self.bisector_dir);
        let plane_normal = Vec3::from_array(self.positive_plane_normal);
        let radius = self.diffraction_radius;
        // A procedural AABB needs non-zero thickness around its mathematical plane
        // so Vulkan traversal can invoke the exact strip intersection shader.
        let plane_epsilon = radius.max(1.0) * 0.001;
        let offsets = [
            radial * radius + plane_normal * plane_epsilon,
            radial * radius - plane_normal * plane_epsilon,
            -radial * radius + plane_normal * plane_epsilon,
            -radial * radius - plane_normal * plane_epsilon,
        ];

        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for point in [Vec3::from_array(self.start), Vec3::from_array(self.end)] {
            for offset in offsets {
                let corner = point + offset;
                min = min.min(corner);
                max = max.max(corner);
            }
        }

        RtAabbSpec {
            min,
            max,
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/scene/gpu/records.rs"]
mod tests;
