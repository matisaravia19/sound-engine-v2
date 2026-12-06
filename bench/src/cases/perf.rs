//! Wall-time costs of the engine's real-time paths.
//!
//! Tracing follows the swept settings; the audio cases use the engine's
//! fixed 1024-frame block at the swept sample rate. Times depend on the
//! machine, so most are only reported. The two real-time budgets are
//! checked: an audio block must render within its own duration, and a
//! moving voice must get its new response within `UPDATE_BUDGET_MS`.

use crate::analysis::percentile;
use crate::case::{Case, Context, Measurement, Trace};
use crate::reference::Complex;
use crate::reference::geometric::{Frame, Layout, Surface};
use glam::{DVec3, Mat4, Vec3, vec3};
use sound_engine::acoustics::IrSample;
use sound_engine::auralization::{AuralizationEngine, PlaySoundRequest, SoundAsset};
use sound_engine::core::config::{
    AcousticsConfig, AirConditions, AuralizationConfig, EngineConfig, IrCacheConfig,
    OutputChannels, SoundConfig,
};
use sound_engine::core::error::SoundResult;
use sound_engine::scene::{
    Complex as EngineComplex, DiffractionEdge, Material, MeshAsset, SceneDescription, SceneManager,
    SceneObject, SceneUpdate, SceneUpdates,
};
use sound_engine::{ListenerPose, PointSource, SoundEngine};
use std::f32::consts::TAU;
use std::hint::black_box;
use std::time::{Duration, Instant};

/// Frames per audio block, the engine's callback size.
const BLOCK_SIZE: usize = 1_024;
/// Blocks rendered before and while measuring.
const WARM_BLOCKS: usize = 10;
const MEASURED_BLOCKS: usize = 100;
/// Voices that must render within the audio deadline.
const REAL_TIME_VOICES: usize = 32;
/// Longest wait, in ms, for a moving voice's new response: a fifth of a
/// block at 48 kHz, so the update fits beside the convolution.
const UPDATE_BUDGET_MS: f64 = 4.0;

pub(super) fn cases() -> Vec<Case> {
    let mut cases = vec![trace_room()];
    cases.extend([1, 8, 32, 64].map(render_blocks));
    cases.extend([32, 256, 2_048, 16_384].map(convolution_methods));
    cases.extend([OutputChannels::Mono, OutputChannels::Stereo].map(voice_updates));
    cases.push(scene_edits());
    cases
}

fn case(
    name: impl Into<String>,
    run: impl Fn(&Context) -> SoundResult<Vec<Measurement>> + 'static,
) -> Case {
    Case {
        name: name.into(),
        group: "perf",
        seeded: false,
        run: Box::new(run),
        scene: None,
    }
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

/// Median, 95th and 99th percentile of `times` in ms.
fn quantiles(name: &str, times: &[Duration]) -> Vec<Measurement> {
    let mut values: Vec<f64> = times.iter().copied().map(ms).collect();
    [0.5, 0.95, 0.99]
        .map(|p| {
            Measurement::report(
                format!("{name} p{:.0}", p * 100.0),
                "ms",
                percentile(&mut values, p),
            )
        })
        .to_vec()
}

/// A 10 x 7 x 3 m room of partly absorbing, partly diffuse walls, traced at
/// the swept settings to eight reflections unless they say otherwise.
fn trace_room() -> Case {
    let mut layout = Layout::default();
    let mut wall = Surface::opaque([Complex::real(0.9); 8]);
    wall.scattering = [0.3; 8];
    let wall = layout.surface(wall);
    layout.cuboid(
        Frame::IDENTITY,
        DVec3::ZERO,
        DVec3::new(10.0, 7.0, 3.0),
        wall,
        false,
    );
    let trace = Trace::new(layout.description(), 8, 1.0);
    case("trace-room", move |context| {
        let times = context.time_traces(&trace, vec3(2.0, 3.0, 1.5), vec3(7.5, 4.0, 1.2), 20)?;
        Ok(quantiles("trace", &times))
    })
}

/// Stereo audio blocks with `voices` voices of a 0.34 s response playing a
/// sine. Up to `REAL_TIME_VOICES` the 99th percentile must stay within the
/// block's duration; more voices only report the cost.
fn render_blocks(voices: usize) -> Case {
    case(format!("render-{voices}-voices"), move |context| {
        let sample_rate = context.settings.sample_rate;
        let mut engine = AuralizationEngine::new(
            context.gpu.clone(),
            SoundConfig {
                output_channels: OutputChannels::Stereo,
                sample_rate,
                ir_num_samples: 16_384,
            },
            AuralizationConfig {
                block_size: BLOCK_SIZE,
            },
        )?;
        let mut ir = vec![IrSample::zero(); 16_384];
        ir[143] = IrSample::new(0.75, 0.25);
        ir[144] = IrSample::new(0.25, 0.75);
        let ir = engine.prepare_impulse_response(&ir)?;
        let frames = (WARM_BLOCKS + MEASURED_BLOCKS + 2) * BLOCK_SIZE;
        let sine = (0..frames)
            .map(|i| (TAU * 1_000.0 * i as f32 / sample_rate as f32).sin())
            .collect();
        let sound = engine.insert_sound(SoundAsset::from_mono_samples(sample_rate, sine)?)?;
        for _ in 0..voices {
            engine.play_sound(PlaySoundRequest::new(sound, ir.clone()))?;
        }
        let mut output = vec![0.0; BLOCK_SIZE * 2];
        for _ in 0..WARM_BLOCKS {
            engine.render_block(&mut output)?;
        }
        let times = (0..MEASURED_BLOCKS)
            .map(|_| {
                let started = Instant::now();
                engine.render_block(&mut output)?;
                Ok(started.elapsed())
            })
            .collect::<SoundResult<Vec<_>>>()?;
        let mut measurements = quantiles("block", &times);
        let deadline = BLOCK_SIZE as f64 / f64::from(sample_rate) * 1_000.0;
        if voices <= REAL_TIME_VOICES {
            let p99 = measurements.pop().expect("three quantiles").value;
            measurements.push(Measurement::at_most("block p99", "ms", p99, deadline));
        }
        Ok(measurements)
    })
}

/// The GPU FFT convolution against a direct FIR on the CPU for one
/// response length: where the FFT starts to pay off.
fn convolution_methods(length: usize) -> Case {
    case(format!("convolution-{length}-taps"), move |context| {
        let sample_rate = context.settings.sample_rate;
        let mut engine = AuralizationEngine::new(
            context.gpu.clone(),
            SoundConfig {
                output_channels: OutputChannels::Stereo,
                sample_rate,
                ir_num_samples: length as u32,
            },
            AuralizationConfig {
                block_size: BLOCK_SIZE,
            },
        )?;
        // A decaying oscillation with a unit first tap.
        let taps: Vec<f32> = (0..length)
            .map(|i| match i {
                0 => 1.0,
                _ => {
                    0.02 * (-6.0 * i as f32 / length as f32).exp() * (i as f32 * 0.754_877_7).sin()
                }
            })
            .collect();
        let stereo: Vec<_> = taps.iter().map(|&tap| IrSample::new(tap, tap)).collect();
        let ir = engine.prepare_impulse_response(&stereo)?;
        let blocks = 5 + 31;
        let mut state = 0x1234_5678_u32;
        let input: Vec<f32> = (0..blocks * BLOCK_SIZE)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / 8_388_608.0 - 1.0
            })
            .collect();
        let sound =
            engine.insert_sound(SoundAsset::from_mono_samples(sample_rate, input.clone())?)?;
        engine.play_sound(PlaySoundRequest::new(sound, ir))?;
        let (mut direct_times, mut fft_times) = (Vec::new(), Vec::new());
        let mut history = vec![0.0_f32; length - 1];
        let mut direct = vec![0.0_f32; BLOCK_SIZE];
        let mut output = vec![0.0; BLOCK_SIZE * 2];
        for (block, chunk) in input.chunks_exact(BLOCK_SIZE).enumerate() {
            let started = Instant::now();
            history.extend_from_slice(chunk);
            for (n, out) in direct.iter_mut().enumerate() {
                // history[length - 1 + n] is the current input sample.
                let newest = length - 1 + n;
                *out = taps
                    .iter()
                    .enumerate()
                    .fold(0.0, |sum, (k, &tap)| tap.mul_add(history[newest - k], sum));
            }
            history.drain(..BLOCK_SIZE);
            black_box(&direct);
            let direct_time = started.elapsed();
            let started = Instant::now();
            engine.render_block(&mut output)?;
            if block >= 5 {
                direct_times.push(direct_time);
                fft_times.push(started.elapsed());
            }
        }
        let mut measurements = quantiles("fft block", &fft_times);
        measurements.extend(quantiles("direct block", &direct_times));
        let median = |times: &[Duration]| {
            let mut values: Vec<f64> = times.iter().copied().map(ms).collect();
            percentile(&mut values, 0.5)
        };
        measurements.push(Measurement::report(
            "fft over direct p50",
            "",
            median(&fft_times) / median(&direct_times).max(1.0e-9),
        ));
        Ok(measurements)
    })
}

/// The public `SoundEngine` path a game drives when a listener moves: cache
/// lookup, a new trace when the cache misses, and the next audio block. The
/// scene is empty and traced with 65,536 rays, so this measures the update
/// machinery rather than tracing.
fn voice_updates(channels: OutputChannels) -> Case {
    let name = match channels {
        OutputChannels::Mono => "voice-update-mono",
        OutputChannels::Stereo => "voice-update-stereo",
    };
    case(name, move |context| {
        let sample_rate = context.settings.sample_rate;
        let mut engine = SoundEngine::new(EngineConfig {
            sound: SoundConfig {
                output_channels: channels,
                sample_rate,
                ir_num_samples: 16_384,
            },
            acoustics: AcousticsConfig {
                listener_ray_count: 65_536,
                max_bounces: 0,
                minimum_throughput: 0.0,
                sampling_seed: context.seed,
                air: Some(AirConditions::STANDARD),
                band_count: context.settings.bands,
            },
            cache: IrCacheConfig::default(),
            head_model: Default::default(),
            auralization: AuralizationConfig {
                block_size: BLOCK_SIZE,
            },
        })?;
        engine.load_scene(SceneDescription::default())?;
        let listener = |x: f32| ListenerPose {
            position: vec3(x, 0.0, 0.0),
            forward: -Vec3::X,
            up: Vec3::Z,
        };
        engine.set_listener_pose(listener(1.0))?;
        let sine = (0..BLOCK_SIZE * 64)
            .map(|i| (TAU * 1_000.0 * i as f32 / sample_rate as f32).sin())
            .collect();
        let sound = engine.insert_sound(SoundAsset::from_mono_samples(sample_rate, sine)?)?;
        let source = engine.create_sound_source(PointSource::new(Vec3::ZERO))?;
        engine.play_sound(sound, source, 1.0)?;
        let mut output = vec![0.0; BLOCK_SIZE * channels.count()];
        engine.render_block(&mut output)?;
        let mut render_after = |x: f32| -> SoundResult<Duration> {
            engine.set_listener_pose(listener(x))?;
            let started = Instant::now();
            engine.render_block(&mut output)?;
            Ok(started.elapsed())
        };
        // Within the default reuse distance, then beyond it.
        let hit = render_after(1.1)?;
        let miss = render_after(1.6)?;
        let updates = (0..101)
            .map(|i| render_after(2.0 + i as f32 * 0.25))
            .collect::<SoundResult<Vec<_>>>()?;
        let mut measurements = vec![
            Measurement::report("cache hit block", "ms", ms(hit)),
            Measurement::report("cache miss block", "ms", ms(miss)),
        ];
        measurements.extend(quantiles("moving block", &updates));
        measurements[3] = Measurement::at_most(
            "moving block p95",
            "ms",
            measurements[3].value,
            UPDATE_BUDGET_MS,
        );
        Ok(measurements)
    })
}

/// Scene edits: a transform on a 900k-vertex mesh on the CPU, and material,
/// transform and edge edits pushed to the GPU in a scene of 64 objects and
/// 16 edges.
fn scene_edits() -> Case {
    case("scene-edits", |context| {
        let material = Material {
            id: 1,
            reflection: [EngineComplex::real(0.9); 8],
            transmission: [EngineComplex::ZERO; 8],
            scattering: [0.0; 8],
        };
        let object = |id: u32, transform| SceneObject {
            id,
            mesh_id: 1,
            material_id: 1,
            transform,
            active: true,
        };
        let mut measurements = Vec::new();

        let mut large = SceneManager::new();
        large.load(SceneDescription {
            meshes: vec![MeshAsset {
                id: 1,
                vertices: [Vec3::ZERO, Vec3::X, Vec3::Y].repeat(300_000),
                indices: Vec::new(),
            }],
            materials: vec![material.clone()],
            objects: vec![object(1, Mat4::IDENTITY)],
            diffraction_edges: Vec::new(),
        })?;
        measurements.push(mean_time("transform, 900k vertices", 32, || {
            let x = (large.version() % 10) as f32;
            large.apply_updates(transform(1, x)).map(drop)
        })?);

        let edge = DiffractionEdge {
            id: 1,
            start: Vec3::ZERO,
            end: Vec3::Y,
            bisector_dir: Vec3::X,
            edge_angle_radians: TAU,
            diffraction_radius: 0.1,
        };
        let mut scene = SceneManager::new();
        scene.load(SceneDescription {
            meshes: vec![MeshAsset {
                id: 1,
                vertices: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
                indices: Vec::new(),
            }],
            materials: vec![material.clone()],
            objects: (1..=64)
                .map(|id| object(id, Mat4::from_translation(Vec3::X * id as f32 * 2.0)))
                .collect(),
            diffraction_edges: (1..=16)
                .map(|id| DiffractionEdge {
                    id,
                    start: Vec3::X * id as f32,
                    end: Vec3::X * id as f32 + Vec3::Y,
                    ..edge.clone()
                })
                .collect(),
        })?;
        let gpu = context.gpu;
        scene.sync_gpu_if_needed(gpu)?;
        let synced = |scene: &mut SceneManager, updates: SceneUpdates| -> SoundResult<()> {
            scene.apply_updates(updates)?;
            black_box(scene.sync_gpu_if_needed(gpu)?);
            Ok(())
        };
        measurements.push(mean_time("material edit and sync", 16, || {
            let reflection = if scene.version().is_multiple_of(2) {
                0.95
            } else {
                0.45
            };
            let replacement = Material {
                id: 1,
                reflection: [EngineComplex::real(reflection); 8],
                transmission: [EngineComplex::ZERO; 8],
                scattering: [0.0; 8],
            };
            synced(
                &mut scene,
                SceneUpdates {
                    updates: vec![SceneUpdate::ReplaceMaterial(replacement)],
                },
            )
        })?);
        measurements.push(mean_time("transform edit and sync", 16, || {
            let z = (scene.version() % 2) as f32;
            synced(&mut scene, transform(1, z))
        })?);
        measurements.push(mean_time("edge edit and sync", 16, || {
            let radius = if scene.version().is_multiple_of(2) {
                0.1
            } else {
                0.2
            };
            let replacement = DiffractionEdge {
                diffraction_radius: radius,
                ..edge.clone()
            };
            synced(
                &mut scene,
                SceneUpdates {
                    updates: vec![SceneUpdate::ReplaceDiffractionEdge(replacement)],
                },
            )
        })?);
        Ok(measurements)
    })
}

fn transform(id: u32, offset: f32) -> SceneUpdates {
    SceneUpdates {
        updates: vec![SceneUpdate::SetTransform {
            id,
            transform: Mat4::from_translation(Vec3::splat(offset)),
        }],
    }
}

/// Median over five rounds of the mean time of `iterations` calls, after
/// four warm-up calls.
fn mean_time(
    name: &str,
    iterations: u32,
    mut operation: impl FnMut() -> SoundResult<()>,
) -> SoundResult<Measurement> {
    for _ in 0..4 {
        operation()?;
    }
    let mut rounds = Vec::new();
    for _ in 0..5 {
        let started = Instant::now();
        for _ in 0..iterations {
            operation()?;
        }
        rounds.push(ms(started.elapsed()) / f64::from(iterations));
    }
    Ok(Measurement::report(
        name,
        "ms",
        percentile(&mut rounds, 0.5),
    ))
}
