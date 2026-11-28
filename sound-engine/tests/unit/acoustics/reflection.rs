//! Hardware regressions for specular reflections connected through their
//! Fresnel zones.

use super::synthesis::{BAND_COUNT, ENERGY_COHERENT, energy_index};
use super::{AcousticPipeline, AcousticPipelineConfig, AcousticQuery};
use crate::core::config::*;
use crate::core::error::SoundResult;
use crate::gpu::backend::VkBackend;
use crate::scene::{Material, MeshAsset, SceneDescription, SceneManager, SceneObject};
use crate::{ListenerPose, PointSource};
use glam::{Mat4, Vec3, vec3};

const IR_SAMPLES: u32 = 16_384;

/// One rigid, smooth square in the plane z = 0, `half_size` meters to each side.
fn plate(half_size: f32) -> SceneDescription {
    let a = vec3(-half_size, -half_size, 0.0);
    let b = vec3(half_size, -half_size, 0.0);
    let c = vec3(half_size, half_size, 0.0);
    let d = vec3(-half_size, half_size, 0.0);
    SceneDescription {
        meshes: vec![MeshAsset {
            id: 1,
            vertices: vec![a, b, c, a, c, d],
            indices: Vec::new(),
            opaque: true,
        }],
        materials: vec![Material {
            id: 1,
            absorption: 0.0,
            scattering: 0.0,
            roughness: 0.0,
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

fn pipeline(gpu: &VkBackend, rays: u32) -> SoundResult<AcousticPipeline> {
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
                max_bounces: 1,
                maximum_path_length: 300.0,
                minimum_throughput: 0.0,
                sampling_seed: 17,
            },
            binaural: BinauralConfig::default(),
        },
    )
}

/// Coherent energy per band, minus the direct path, over the image-source
/// energy 1 / D^2.
fn reflected_ratio(
    gpu: &VkBackend,
    pipeline: &AcousticPipeline,
    scene: SceneDescription,
    source: Vec3,
    listener: Vec3,
) -> SoundResult<[f64; BAND_COUNT]> {
    let mut manager = SceneManager::new();
    manager.load(scene)?;
    let query = AcousticQuery {
        query_id: 0,
        source: PointSource::new(source),
        listener: ListenerPose::new(listener, Vec3::X, Vec3::Z),
    }
    .canonicalized()?;
    let energy = pipeline.trace_band_energy(gpu, &mut manager, &query)?;
    let direct = 1.0 / f64::from(source.distance_squared(listener));
    let image = vec3(source.x, source.y, -source.z);
    let reflected = 1.0 / f64::from(image.distance_squared(listener));
    let mut bands = [0.0; BAND_COUNT];
    for (band, ratio) in bands.iter_mut().enumerate() {
        let total: f64 = (0..IR_SAMPLES as usize)
            .map(|sample| f64::from(energy[energy_index(sample, 0, ENERGY_COHERENT, band)]))
            .sum();
        *ratio = (total - direct) / reflected;
    }
    Ok(bands)
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn a_large_mirror_reflects_the_image_source_energy_in_every_band() -> SoundResult<()> {
    // The Fresnel window integrates to one over an infinite plane, so a plane
    // much larger than every band's zone returns the image energy exactly.
    let gpu = VkBackend::new()?;
    let pipeline = pipeline(&gpu, 1_048_576)?;
    for (source, listener) in [
        (vec3(0.0, 0.0, 1.5), vec3(3.0, 0.5, 1.2)),
        (vec3(-4.0, 1.0, 2.0), vec3(5.0, -2.0, 0.6)),
    ] {
        let forward = reflected_ratio(&gpu, &pipeline, plate(150.0), source, listener)?;
        let swapped = reflected_ratio(&gpu, &pipeline, plate(150.0), listener, source)?;
        println!("forward={forward:?}\nswapped={swapped:?}");
        for band in 0..BAND_COUNT {
            assert!((forward[band] - 1.0).abs() < 0.03, "band {band}: {forward:?}");
            assert!((swapped[band] - 1.0).abs() < 0.03, "band {band}: {swapped:?}");
        }
    }
    Ok(())
}
