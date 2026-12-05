//! Transmission through closed objects: once per object, on entering it.

use super::bands::{AMPLITUDE_IMAGINARY, AMPLITUDE_REAL, TracedBands};
use super::{AcousticPipeline, AcousticPipelineConfig, AcousticQuery};
use crate::core::config::*;
use crate::core::error::SoundResult;
use crate::gpu::backend::VkBackend;
use crate::scene::BAND_COUNT;
use crate::scene::{Material, MeshAsset, SceneDescription, SceneManager, SceneObject};
use crate::{ListenerPose, PointSource};
use glam::{Mat4, Vec3, vec3};

const IR_SAMPLES: u32 = 16_384;
const WALL_MATERIAL: u32 = 1;
const FLOOR_MATERIAL: u32 = 2;
const TRANSMISSION: [f32; 8] = [0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01];
const TRANSMISSION_PHASE: [f32; 8] = [-0.2, -0.4, -0.6, -0.8, -1.0, -1.2, -1.4, -1.5];

/// Closed box between `min` and `max` whose triangles wind counter-clockwise
/// seen from outside.
fn closed_box(min: Vec3, max: Vec3) -> Vec<Vec3> {
    let mut vertices = Vec::new();
    for axis in 0..3 {
        // e_u x e_v = e_axis, so (u, v) corners in counter-clockwise order
        // face +axis; the reversed order faces -axis.
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        for (side, outward) in [(min[axis], false), (max[axis], true)] {
            let corner = |a: f32, b: f32| {
                let mut point = Vec3::ZERO;
                point[axis] = side;
                point[u] = a;
                point[v] = b;
                point
            };
            let mut quad = [
                corner(min[u], min[v]),
                corner(max[u], min[v]),
                corner(max[u], max[v]),
                corner(min[u], max[v]),
            ];
            if !outward {
                quad.reverse();
            }
            vertices.extend([quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]]);
        }
    }
    vertices
}

fn mesh(id: u32, vertices: Vec<Vec3>) -> MeshAsset {
    MeshAsset {
        id,
        vertices,
        indices: Vec::new(),
    }
}

fn object(id: u32, mesh_id: u32, material_id: u32, transform: Mat4) -> SceneObject {
    SceneObject {
        id,
        mesh_id,
        material_id,
        transform,
        active: true,
    }
}

/// Fully absorbing walls, letting `TRANSMISSION` through, and a rigid
/// mirror material.
fn materials() -> Vec<Material> {
    vec![
        Material {
            id: WALL_MATERIAL,
            absorption: [1.0; 8],
            scattering: [0.0; 8],
            transmission: TRANSMISSION,
            transmission_phase: TRANSMISSION_PHASE,
            reflection_phase: [0.0; 8],
            roughness: 0.0,
        },
        Material {
            id: FLOOR_MATERIAL,
            absorption: [0.0; 8],
            scattering: [0.0; 8],
            transmission: [0.0; 8],
            transmission_phase: [0.0; 8],
            reflection_phase: [0.0; 8],
            roughness: 0.0,
        },
    ]
}

/// Walls `thickness` meters thick across x = `centers`, 20 m in y and z.
fn walls(thickness: f32, centers: &[f32], transform: Mat4) -> SceneDescription {
    let half = thickness / 2.0;
    SceneDescription {
        meshes: centers
            .iter()
            .enumerate()
            .map(|(index, &x)| {
                mesh(
                    index as u32 + 1,
                    closed_box(vec3(x - half, -10.0, -10.0), vec3(x + half, 10.0, 10.0)),
                )
            })
            .collect(),
        materials: materials(),
        objects: (1..=centers.len() as u32)
            .map(|id| object(id, id, WALL_MATERIAL, transform))
            .collect(),
        diffraction_edges: Vec::new(),
    }
}

fn pipeline(gpu: &VkBackend, rays: u32, bounces: u32) -> SoundResult<AcousticPipeline> {
    AcousticPipeline::new(
        gpu,
        AcousticPipelineConfig {
            sound: SoundConfig {
                output_channels: OutputChannels::Mono,
                sample_rate: 48_000,
                ir_num_samples: IR_SAMPLES,
            },
            tracing: AcousticsConfig {
                listener_ray_count: rays,
                max_bounces: bounces,
                minimum_throughput: 0.0,
                sampling_seed: 23,
                air: None,
                band_count: 8,
            },
            head_model: HeadModelConfig::default(),
        },
    )
}

/// Real and imaginary pressure per band summed over the response.
fn total_amplitude(
    gpu: &VkBackend,
    pipeline: &AcousticPipeline,
    scene: SceneDescription,
    source: Vec3,
    listener: Vec3,
) -> SoundResult<[[f64; BAND_COUNT]; 2]> {
    let mut manager = SceneManager::new();
    manager.load(scene)?;
    let query = AcousticQuery {
        query_id: 0,
        source: PointSource::new(source),
        listener: ListenerPose::new(listener, Vec3::X, Vec3::Z),
    }
    .canonicalized()?;
    let amplitude = pipeline.trace_band_amplitude(gpu, &mut manager, &query)?;
    Ok([AMPLITUDE_REAL, AMPLITUDE_IMAGINARY].map(|part| {
        std::array::from_fn(|band| {
            (0..IR_SAMPLES as usize)
                .map(|sample| {
                    f64::from(
                        amplitude[TracedBands::OCTAVES.amplitude_index(sample, 0, part, band)],
                    )
                })
                .sum()
        })
    }))
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn direct_sound_through_walls_is_attenuated_once_per_wall() -> SoundResult<()> {
    // The direct path is one visibility ray, so its amplitude is exact: each
    // wall it crosses multiplies 1 / d by the square root of its transmission
    // and adds its phase once, however thick the wall and whichever way its
    // transform is handed.
    let gpu = VkBackend::new()?;
    let pipeline = pipeline(&gpu, 1, 0)?;
    let source = vec3(3.0, 0.4, 0.2);
    let listener = vec3(-3.0, -0.3, 0.5);
    let free_field = 1.0 / f64::from(source.distance(listener));
    let mirrored = Mat4::from_scale(vec3(-1.0, 1.0, 1.0));
    for (scene, crossings) in [
        (walls(0.01, &[0.0], Mat4::IDENTITY), 1),
        (walls(1.0, &[0.0], Mat4::IDENTITY), 1),
        (walls(0.2, &[0.0], mirrored), 1),
        (walls(0.2, &[-1.0, 1.0], Mat4::IDENTITY), 2),
    ] {
        let [real, imaginary] = total_amplitude(&gpu, &pipeline, scene, source, listener)?;
        for band in 0..BAND_COUNT {
            let size = free_field * f64::from(TRANSMISSION[band]).sqrt().powi(crossings);
            let phase = f64::from(TRANSMISSION_PHASE[band]) * f64::from(crossings);
            assert!(
                (real[band] / size - phase.cos()).abs() < 1e-4
                    && (imaginary[band] / size - phase.sin()).abs() < 1e-4,
                "band {band}, {crossings} crossings: {real:?} {imaginary:?}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn a_reflection_behind_a_wall_is_reached_through_it() -> SoundResult<()> {
    // The listener sees a large mirror floor only through the wall: traced
    // paths cross the wall, reflect and connect to the source, so the
    // reflection arrives with the image-source amplitude times the wall's
    // pressure factor. Bands from 1 kHz up, whose Fresnel zones fit on the
    // floor.
    let gpu = VkBackend::new()?;
    let pipeline = pipeline(&gpu, 1_048_576, 2)?;
    let source = vec3(4.0, 0.0, 1.0);
    let listener = vec3(-1.0, 0.0, 2.0);
    for transform in [Mat4::IDENTITY, Mat4::from_scale(vec3(-1.0, 1.0, 1.0))] {
        let mut scene = walls(0.2, &[0.0], transform);
        scene.meshes.push(mesh(
            2,
            closed_box(vec3(0.5, -50.0, -1.0), vec3(50.0, 50.0, 0.0)),
        ));
        scene
            .objects
            .push(object(2, 2, FLOOR_MATERIAL, Mat4::IDENTITY));
        let [real, imaginary] = total_amplitude(&gpu, &pipeline, scene, source, listener)?;
        let direct = 1.0 / f64::from(source.distance(listener));
        let image = vec3(source.x, source.y, -source.z);
        let reflected = 1.0 / f64::from(image.distance(listener));
        // Both arrivals cross the wall once, so both carry its pressure
        // factor; what is left after removing the direct one is the
        // reflection.
        let ratio: Vec<f64> = (0..BAND_COUNT)
            .map(|band| {
                let factor = f64::from(TRANSMISSION[band]).sqrt();
                let phase = f64::from(TRANSMISSION_PHASE[band]);
                let reflected_real = real[band] - direct * factor * phase.cos();
                let reflected_imaginary = imaginary[band] - direct * factor * phase.sin();
                reflected_real.hypot(reflected_imaginary) / (reflected * factor)
            })
            .collect();
        println!("ratio={ratio:?}");
        for (band, value) in ratio.iter().enumerate().skip(4) {
            assert!((value - 1.0).abs() < 0.05, "band {band}: {ratio:?}");
        }
    }
    Ok(())
}

#[test]
fn transmission_cannot_exceed_absorption() {
    let mut scene = walls(0.2, &[0.0], Mat4::IDENTITY);
    scene.materials[0].absorption = [0.3; 8];
    assert!(SceneManager::new().load(scene).is_err());
}
