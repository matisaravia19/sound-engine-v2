//! Hardware regressions for specular reflections connected through their
//! Fresnel zones.

use super::bands::{AMPLITUDE_IMAGINARY, AMPLITUDE_REAL, TracedBands};
use super::{AcousticPipeline, AcousticPipelineConfig, AcousticQuery};
use crate::core::config::*;
use crate::core::error::SoundResult;
use crate::core::units::SPEED_OF_SOUND_METERS_PER_SECOND;
use crate::gpu::backend::VkBackend;
use crate::scene::BAND_COUNT;
use crate::scene::{Material, MeshAsset, SceneDescription, SceneManager, SceneObject};
use crate::{ListenerPose, PointSource};
use glam::{Mat4, Vec3, vec3};

const IR_SAMPLES: u32 = 16_384;

/// One rigid, smooth square in the plane z = 0, `half_size` meters to each side.
fn plate(half_size: f32) -> SceneDescription {
    plates(half_size, &[0.0], [0.0; 8], [0.0; 8])
}

/// Squares `half_size` meters to each side in the planes z = `heights`, all
/// of one material.
fn plates(
    half_size: f32,
    heights: &[f32],
    absorption: [f32; 8],
    scattering: [f32; 8],
) -> SceneDescription {
    let vertices = heights
        .iter()
        .flat_map(|&z| {
            let a = vec3(-half_size, -half_size, z);
            let b = vec3(half_size, -half_size, z);
            let c = vec3(half_size, half_size, z);
            let d = vec3(-half_size, half_size, z);
            [a, b, c, a, c, d]
        })
        .collect();
    SceneDescription {
        meshes: vec![MeshAsset {
            id: 1,
            vertices,
            indices: Vec::new(),
        }],
        materials: vec![Material {
            id: 1,
            absorption,
            scattering,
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
            active: true,
        }],
        diffraction_edges: Vec::new(),
    }
}

fn pipeline(gpu: &VkBackend, rays: u32) -> SoundResult<AcousticPipeline> {
    pipeline_with_bounces(gpu, rays, 1)
}

fn pipeline_with_bounces(
    gpu: &VkBackend,
    rays: u32,
    bounces: u32,
) -> SoundResult<AcousticPipeline> {
    pipeline_with_air(gpu, rays, bounces, None)
}

fn pipeline_with_air(
    gpu: &VkBackend,
    rays: u32,
    bounces: u32,
    air: Option<AirConditions>,
) -> SoundResult<AcousticPipeline> {
    pipeline_with_bands(gpu, rays, bounces, air, 8)
}

fn pipeline_with_bands(
    gpu: &VkBackend,
    rays: u32,
    bounces: u32,
    air: Option<AirConditions>,
    band_count: u32,
) -> SoundResult<AcousticPipeline> {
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
                sampling_seed: 17,
                air,
                band_count,
            },
            head_model: HeadModelConfig::default(),
        },
    )
}

/// Total real pressure per band, minus the direct path, over the
/// image-source amplitude 1 / D.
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
    let amplitude = pipeline.trace_band_amplitude(gpu, &mut manager, &query)?;
    let direct = 1.0 / f64::from(source.distance(listener));
    let image = vec3(source.x, source.y, -source.z);
    let reflected = 1.0 / f64::from(image.distance(listener));
    let mut bands = [0.0; BAND_COUNT];
    for (band, ratio) in bands.iter_mut().enumerate() {
        let total: f64 = (0..IR_SAMPLES as usize)
            .map(|sample| {
                f64::from(
                    amplitude
                        [TracedBands::OCTAVES.amplitude_index(sample, 0, AMPLITUDE_REAL, band)],
                )
            })
            .sum();
        *ratio = (total - direct) / reflected;
    }
    Ok(bands)
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn a_large_mirror_reflects_the_image_source_amplitude_in_every_band() -> SoundResult<()> {
    // The Fresnel window integrates to one over an infinite plane, so a plane
    // much larger than every band's zone returns the image amplitude exactly.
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
            assert!(
                (forward[band] - 1.0).abs() < 0.03,
                "band {band}: {forward:?}"
            );
            assert!(
                (swapped[band] - 1.0).abs() < 0.03,
                "band {band}: {swapped:?}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn specular_reflections_add_the_material_phase_once_per_bounce() -> SoundResult<()> {
    // Between a floor and a ceiling, the first-order images arrive with one
    // reflection phase and the second-order ones with two. Each image source
    // arrives at its exact delay, so its phase is read from the samples there.
    const PHASE: [f32; 8] = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5];
    let gpu = VkBackend::new()?;
    let pipeline = pipeline_with_bounces(&gpu, 1_048_576, 2)?;
    let mut scene = plates(150.0, &[0.0, 3.0], [0.0; 8], [0.0; 8]);
    scene.materials[0].reflection_phase = PHASE;
    let mut manager = SceneManager::new();
    manager.load(scene)?;
    let (source, listener) = (vec3(0.0, 0.0, 1.0), vec3(2.0, 0.5, 1.4));
    let query = AcousticQuery {
        query_id: 0,
        source: PointSource::new(source),
        listener: ListenerPose::new(listener, Vec3::X, Vec3::Z),
    }
    .canonicalized()?;
    let amplitude = pipeline.trace_band_amplitude(&gpu, &mut manager, &query)?;
    for (image_z, reflections) in [(-1.0, 1), (5.0, 1), (7.0, 2), (-5.0, 2)] {
        let image = vec3(source.x, source.y, image_z);
        let sample = (image.distance(listener) / SPEED_OF_SOUND_METERS_PER_SECOND * 48_000.0)
            .round() as usize;
        for band in 0..BAND_COUNT {
            let [cos, sin] = [AMPLITUDE_REAL, AMPLITUDE_IMAGINARY].map(|part| {
                (sample - 2..=sample + 2)
                    .map(|at| {
                        f64::from(
                            amplitude[TracedBands::OCTAVES.amplitude_index(at, 0, part, band)],
                        )
                    })
                    .sum::<f64>()
            });
            let expected = f64::from(PHASE[band]) * f64::from(reflections);
            let error = (sin.atan2(cos) - expected + std::f64::consts::PI)
                .rem_euclid(std::f64::consts::TAU)
                - std::f64::consts::PI;
            assert!(
                cos.hypot(sin) > 0.0 && error.abs() < 1.0e-3,
                "image z={image_z}, band {band}: phase {} expected {expected}",
                sin.atan2(cos)
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn merged_bands_reflect_the_material_averaged_over_their_octaves() -> SoundResult<()> {
    // Three bands cover octaves 0-1, 2-4 and 5-7. A large mirror returns the
    // image amplitude times each band's pressure factor: the square root of
    // the reflected energy averaged over its octaves, at the mean phase.
    const ABSORPTION: [f32; 8] = [0.0, 0.2, 0.1, 0.3, 0.5, 0.2, 0.4, 0.6];
    const PHASE: [f32; 8] = [0.2, 0.4, 3.0, -3.0, 3.1, 0.0, 0.3, 0.6];
    let bands = TracedBands::new(3)?;
    let gpu = VkBackend::new()?;
    let pipeline = pipeline_with_bands(&gpu, 1_048_576, 1, None, 3)?;
    let mut scene = plates(150.0, &[0.0], ABSORPTION, [0.0; 8]);
    scene.materials[0].reflection_phase = PHASE;
    let mut manager = SceneManager::new();
    manager.load(scene)?;
    let (source, listener) = (vec3(0.0, 0.0, 1.0), vec3(2.0, 0.5, 1.4));
    let query = AcousticQuery {
        query_id: 0,
        source: PointSource::new(source),
        listener: ListenerPose::new(listener, Vec3::X, Vec3::Z),
    }
    .canonicalized()?;
    let amplitude = pipeline.trace_band_amplitude(&gpu, &mut manager, &query)?;
    assert_eq!(
        amplitude.len(),
        IR_SAMPLES as usize * bands.values_per_sample()
    );
    let image = vec3(source.x, source.y, -source.z);
    let distance = image.distance(listener);
    let sample = (distance / SPEED_OF_SOUND_METERS_PER_SECOND * 48_000.0).round() as usize;
    for band in 0..bands.count() {
        let octaves = bands.octaves(band);
        let count = octaves.len() as f64;
        let reflection = octaves
            .clone()
            .map(|octave| 1.0 - f64::from(ABSORPTION[octave]))
            .sum::<f64>()
            / count;
        let (cos, sin) = octaves.fold((0.0, 0.0), |(cos, sin), octave| {
            let phase = f64::from(PHASE[octave]);
            (cos + phase.cos(), sin + phase.sin())
        });
        let [re, im] = [AMPLITUDE_REAL, AMPLITUDE_IMAGINARY].map(|part| {
            (sample - 2..=sample + 2)
                .map(|at| f64::from(amplitude[bands.amplitude_index(at, 0, part, band)]))
                .sum::<f64>()
        });
        let magnitude = re.hypot(im) * f64::from(distance);
        let phase_error = (im.atan2(re) - sin.atan2(cos) + std::f64::consts::PI)
            .rem_euclid(std::f64::consts::TAU)
            - std::f64::consts::PI;
        assert!(
            (magnitude / reflection.sqrt() - 1.0).abs() < 0.03 && phase_error.abs() < 1.0e-3,
            "band {band}: magnitude {magnitude} expected {}, phase error {phase_error}",
            reflection.sqrt()
        );
    }
    Ok(())
}

/// Total traced real pressure per band, minus the lossless direct path.
/// Diffuse arrivals have random signs, so they add noise around zero.
fn indirect_amplitude(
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
    let amplitude = pipeline.trace_band_amplitude(gpu, &mut manager, &query)?;
    let direct = 1.0 / f64::from(source.distance(listener));
    let mut bands = [0.0; BAND_COUNT];
    for (band, total) in bands.iter_mut().enumerate() {
        *total = (0..IR_SAMPLES as usize)
            .map(|sample| {
                f64::from(
                    amplitude
                        [TracedBands::OCTAVES.amplitude_index(sample, 0, AMPLITUDE_REAL, band)],
                )
            })
            .sum::<f64>()
            - direct;
    }
    Ok(bands)
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn per_band_materials_match_uniform_materials_band_by_band() -> SoundResult<()> {
    // Paths choose one continuation for all bands and reweight each band, so
    // a band of a mixed material must carry what a uniform material with that
    // band's coefficients carries, over several bounces between two plates.
    // Diffuse arrivals have random signs and add only noise to the summed
    // pressure, so fully diffuse bands, which have no mirror part, are
    // skipped.
    let gpu = VkBackend::new()?;
    let pipeline = pipeline_with_bounces(&gpu, 1_048_576, 4)?;
    let (source, listener) = (vec3(-1.0, 0.5, 1.5), vec3(2.0, -0.5, 2.2));
    let heights = [0.0, 4.0];
    let absorption = [0.0, 0.1, 0.3, 0.1, 0.0, 0.3, 0.1, 0.0];
    let scattering = [0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0];
    let mixed = indirect_amplitude(
        &gpu,
        &pipeline,
        plates(150.0, &heights, absorption, scattering),
        source,
        listener,
    )?;
    for band in (0..BAND_COUNT).filter(|&band| scattering[band] < 1.0) {
        let uniform = indirect_amplitude(
            &gpu,
            &pipeline,
            plates(
                150.0,
                &heights,
                [absorption[band]; 8],
                [scattering[band]; 8],
            ),
            source,
            listener,
        )?;
        let ratio = mixed[band] / uniform[band];
        println!("band {band}: mixed / uniform = {ratio:.4}");
        assert!((ratio - 1.0).abs() < 0.03, "band {band}: {ratio}");
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn air_absorbs_each_arrival_over_its_path_length() -> SoundResult<()> {
    // Direct sound and the mirror reflection lose exp(-m L) of their energy,
    // so exp(-m L / 2) of their pressure, over their own lengths L, band by
    // band.
    let gpu = VkBackend::new()?;
    let pipeline = pipeline_with_air(&gpu, 1_048_576, 1, Some(AirConditions::STANDARD))?;
    let absorption = AirConditions::STANDARD.energy_absorption_per_meter();
    let (source, listener) = (vec3(-20.0, 3.0, 6.0), vec3(25.0, -4.0, 4.0));
    let image = vec3(source.x, source.y, -source.z);
    let direct_length = f64::from(source.distance(listener));
    let image_length = f64::from(image.distance(listener));
    let traced = indirect_amplitude(&gpu, &pipeline, plate(150.0), source, listener)?;
    for band in 0..BAND_COUNT {
        let m = f64::from(absorption[band]);
        // indirect_amplitude subtracts the lossless direct sound.
        let total = traced[band] + 1.0 / direct_length;
        let expected = (-0.5 * m * direct_length).exp() / direct_length
            + (-0.5 * m * image_length).exp() / image_length;
        let ratio = total / expected;
        println!("band {band}: traced / expected = {ratio:.4}");
        assert!((ratio - 1.0).abs() < 0.03, "band {band}: {ratio}");
    }
    Ok(())
}
