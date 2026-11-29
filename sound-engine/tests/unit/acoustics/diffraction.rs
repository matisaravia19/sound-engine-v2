//! Hardware regressions for Uncertainty-Based Diffraction at a thin screen.

use super::synthesis::{BAND_COUNT, ENERGY_COHERENT, energy_index};
use super::{AcousticPipeline, AcousticPipelineConfig, AcousticQuery};
use crate::core::config::*;
use crate::core::error::SoundResult;
use crate::gpu::backend::VkBackend;
use crate::scene::{
    DiffractionEdge, Material, MeshAsset, SceneDescription, SceneManager, SceneObject,
};
use crate::{ListenerPose, PointSource};
use glam::{Mat4, Vec3, vec3};

const IR_SAMPLES: u32 = 16_384;
const BAND_125_HZ: usize = 1;
const BAND_1_KHZ: usize = 4;
const BAND_4_KHZ: usize = 6;

/// One absorbing thin screen in the plane z = 0 covering x >= 0, with its free
/// edge on the y axis. `with_screen = false` keeps only the edge's strip.
fn half_plane(radius: f32, with_screen: bool) -> SceneDescription {
    let a = vec3(0.0, -40.0, 0.0);
    let b = vec3(40.0, -40.0, 0.0);
    let c = vec3(40.0, 40.0, 0.0);
    let d = vec3(0.0, 40.0, 0.0);
    SceneDescription {
        meshes: vec![MeshAsset {
            id: 1,
            vertices: vec![a, b, c, a, c, d],
            indices: Vec::new(),
        }],
        materials: vec![Material {
            id: 1,
            absorption: [1.0; 8],
            scattering: [0.0; 8],
            transmission: [0.0; 8],
            transmission_phase: [0.0; 8],
            reflection_phase: [0.0; 8],
            roughness: 0.0,
        }],
        objects: vec![SceneObject {
            id: 1,
            mesh_id: 1,
            material_id: 1,
            transform: Mat4::IDENTITY,
            active: with_screen,
        }],
        diffraction_edges: vec![DiffractionEdge {
            id: 1,
            start: d,
            end: a,
            bisector_dir: -Vec3::X,
            edge_angle_radians: std::f32::consts::TAU,
            diffraction_radius: radius,
        }],
    }
}

fn pipeline(gpu: &VkBackend) -> SoundResult<AcousticPipeline> {
    AcousticPipeline::new(
        gpu,
        AcousticPipelineConfig {
            sound: SoundConfig {
                output_channels: OutputChannels::Mono,
                sample_rate: 48_000,
                ir_num_samples: IR_SAMPLES,
            },
            tracing: AcousticsConfig {
                listener_ray_count: 4_194_304,
                max_bounces: 1,
                minimum_throughput: 0.0,
                sampling_seed: 51,
                air: None,
            },
            head_model: HeadModelConfig::default(),
        },
    )
}

/// Total coherent energy per band received from a source 5 m below the edge
/// plane by a listener 5 m above it at x = `offset`. The straight line crosses
/// z = 0 at x = offset / 2: negative offsets are lit, positive ones shadowed.
fn band_energy(
    gpu: &VkBackend,
    pipeline: &AcousticPipeline,
    scene: SceneDescription,
    offset: f32,
) -> SoundResult<[f64; BAND_COUNT]> {
    let mut manager = SceneManager::new();
    manager.load(scene)?;
    let query = AcousticQuery {
        query_id: 0,
        source: PointSource::new(vec3(0.0, 0.0, -5.0)),
        listener: ListenerPose::new(vec3(offset, 0.0, 5.0), -Vec3::Z, Vec3::Y),
    }
    .canonicalized()?;
    let energy = pipeline.trace_band_energy(gpu, &mut manager, &query)?;
    let mut bands = [0.0; BAND_COUNT];
    for sample in 0..IR_SAMPLES as usize {
        for (band, total) in bands.iter_mut().enumerate() {
            *total += f64::from(energy[energy_index(sample, 0, ENERGY_COHERENT, band)]);
        }
    }
    Ok(bands)
}

fn free_field_energy(offset: f32) -> f64 {
    1.0 / (f64::from(offset).powi(2) + 100.0)
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn a_strip_alone_redistributes_without_creating_or_losing_energy() -> SoundResult<()> {
    // Without the screen the listener sees the source. Its line of sight
    // crosses the 4 m strip in the middle, at x = -2. Rays near it are
    // deflected away and neighbours are deflected into it, so the received
    // energy stays at free field. That balance needs deflection much narrower
    // than the 2 m to either strip border, which holds from 500 Hz up; lower
    // bands deflect across the border, where nothing compensates them.
    let gpu = VkBackend::new()?;
    let pipeline = pipeline(&gpu)?;
    let offset = -4.0_f32;
    let bands = band_energy(&gpu, &pipeline, half_plane(4.0, false), offset)?;
    for (band, energy) in bands.iter().enumerate() {
        let ratio = energy / free_field_energy(offset);
        println!("band={band} ratio={ratio}");
        if band >= 3 {
            assert!((ratio - 1.0).abs() < 0.05, "band {band}: {ratio}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn screen_shadow_is_continuous_deepens_and_favours_low_frequencies() -> SoundResult<()> {
    let gpu = VkBackend::new()?;
    let pipeline = pipeline(&gpu)?;
    let offsets = [-10.0_f32, -0.1, 0.1, 0.5, 1.0, 2.0];
    let mut levels = Vec::new();
    for offset in offsets {
        let bands = band_energy(&gpu, &pipeline, half_plane(4.0, true), offset)?;
        let relative: Vec<f64> = bands
            .iter()
            .map(|energy| 10.0 * (energy / free_field_energy(offset)).log10())
            .collect();
        println!("offset={offset} relative dB per band={relative:?}");
        levels.push(relative);
    }

    // Far in the lit zone the line of sight misses the strip, so the direct
    // path is exact and deflected rays add little.
    assert!(
        levels[0][BAND_1_KHZ].abs() < 0.5,
        "far lit: {:?}",
        levels[0]
    );
    // Crossing the shadow boundary changes the level smoothly.
    let step = levels[1][BAND_1_KHZ] - levels[2][BAND_1_KHZ];
    assert!(step.abs() < 3.0, "boundary step {step} dB");
    // Deeper shadow is quieter.
    for pair in levels[2..].windows(2) {
        assert!(pair[1][BAND_1_KHZ] < pair[0][BAND_1_KHZ], "{pair:?}");
    }
    // Low frequencies bend further into the shadow than high ones.
    let deep = &levels[levels.len() - 1];
    assert!(deep[BAND_125_HZ] > deep[BAND_1_KHZ] && deep[BAND_1_KHZ] > deep[BAND_4_KHZ]);
    Ok(())
}
