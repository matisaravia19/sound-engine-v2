//! Rebuilds the impulse response of a sandbox debug snapshot (CR4 with the
//! sandbox's inferred edges) at a given pose, with settings that can differ
//! from the snapshot's, and reports its level and largest arrival.
//!
//! Usage: snapshot_replay --listener X,Y,Z --forward X,Y,Z --up X,Y,Z
//!        --source X,Y,Z [--rays N] [--bounces N] [--seed N] [--rate HZ]
//!        [--seconds S] [--no-edges] [--output FILE] [--scan RADIUS,STEP]
//! Prints one line: energy, largest arrival (time and size relative to the
//! direct sound) per channel sum. --output writes the stereo IR as CSV.
//! --scan also rebuilds it on a grid of listener positions within RADIUS
//! (the sandbox reuses a cached IR within 0.2 m) and prints the five with the
//! largest arrival relative to the direct sound.
#[path = "../src/scenes/diffraction.rs"]
#[allow(dead_code)]
mod diffraction;

use acoustic_fixtures::{read_positions, read_scene};
use glam::Vec3;
use sound_engine::acoustics::{AcousticPipeline, AcousticPipelineConfig, AcousticQuery};
use sound_engine::core::config::*;
use sound_engine::gpu::backend::VkBackend;
use sound_engine::scene::SceneManager;
use sound_engine::{ListenerPose, PointSource};
use std::collections::BTreeMap;
use std::io::Write as _;

fn vector(text: &str) -> Result<Vec3, Box<dyn std::error::Error>> {
    let parts: Vec<f32> = text
        .split(',')
        .map(|p| p.trim().parse::<f32>())
        .collect::<Result<_, _>>()?;
    if parts.len() != 3 {
        return Err(format!("expected X,Y,Z: {text}").into());
    }
    Ok(Vec3::new(parts[0], parts[1], parts[2]))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut options = BTreeMap::new();
    let mut edges = true;
    let mut args = std::env::args().skip(1);
    while let Some(key) = args.next() {
        if key == "--no-edges" {
            edges = false;
            continue;
        }
        options.insert(key, args.next().ok_or("missing option value")?);
    }
    let get = |key: &str| options.get(key).cloned();
    let listener = vector(&get("--listener").ok_or("--listener is required")?)?;
    let forward = vector(&get("--forward").unwrap_or("-1,0,0".into()))?;
    let up = vector(&get("--up").unwrap_or("0,1,0".into()))?;
    let source = vector(&get("--source").ok_or("--source is required")?)?;
    let rays: u32 = get("--rays").unwrap_or("65536".into()).parse()?;
    let bounces: u32 = get("--bounces").unwrap_or("3".into()).parse()?;
    let seed: u32 = get("--seed").unwrap_or("0".into()).parse()?;
    let rate: u32 = get("--rate").unwrap_or("48000".into()).parse()?;
    let seconds: f32 = get("--seconds").unwrap_or("2".into()).parse()?;

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../output/bras-extended-20260909/fixtures");
    let mut description = read_scene(root.join("CR4_room.scene"))?;
    let pairs = read_positions(root.join("CR4_room.csv"))?;
    if edges {
        let mut triangles = Vec::new();
        for object in description.objects.iter().filter(|o| o.active) {
            let mesh = description
                .meshes
                .iter()
                .find(|m| m.id == object.mesh_id)
                .ok_or("missing mesh")?;
            // Unindexed meshes list their triangles' corners in order.
            let corners: Vec<Vec3> = if mesh.indices.is_empty() {
                mesh.vertices.clone()
            } else {
                mesh.indices
                    .iter()
                    .map(|&i| mesh.vertices[i as usize])
                    .collect()
            };
            for t in corners.chunks_exact(3) {
                triangles.push([0, 1, 2].map(|i| object.transform.transform_point3(t[i])));
            }
        }
        // The same air points as the sandbox, so the same edges are inferred.
        let air: Vec<Vec3> = pairs.iter().flat_map(|p| [p.source, p.listener]).collect();
        description.diffraction_edges = diffraction::infer(&triangles, &air);
    }

    let gpu = VkBackend::new()?;
    let mut scene = SceneManager::new();
    scene.load(description)?;
    let pipeline = AcousticPipeline::new(
        &gpu,
        AcousticPipelineConfig {
            sound: SoundConfig {
                output_channels: OutputChannels::Stereo,
                sample_rate: rate,
                ir_num_samples: (seconds * rate as f32).round() as u32,
            },
            tracing: AcousticsConfig {
                listener_ray_count: rays,
                max_bounces: bounces,
                minimum_throughput: 1.0e-6,
                sampling_seed: seed,
                air: Some(AirConditions::STANDARD),
                band_count: 8,
            },
            head_model: HeadModelConfig::default(),
        },
    )?;
    let mut build = |listener: Vec3| {
        pipeline.build_ir(
            &gpu,
            &mut scene,
            AcousticQuery {
                query_id: 0,
                source: PointSource::new(source),
                listener: ListenerPose::new(listener, forward, up),
            },
        )
    };
    // Largest arrival over both channels: (sample, value).
    let largest = |samples: &[sound_engine::acoustics::IrSample]| {
        samples
            .iter()
            .map(|s| s.left.abs().max(s.right.abs()))
            .enumerate()
            .fold((0, 0.0_f32), |best, (i, v)| if v > best.1 { (i, v) } else { best })
    };
    let ir = build(listener)?;
    let direct = 1.0 / source.distance(listener);
    let (peak_index, peak) = largest(&ir.samples);
    println!(
        "energy {:.4e} peak {:.4e} at {:.1} ms ({:.2}x direct, direct at {:.1} ms)",
        ir.energy,
        peak,
        peak_index as f32 / rate as f32 * 1000.0,
        peak / direct,
        source.distance(listener) / 343.0 * 1000.0,
    );
    if let Some(scan) = get("--scan") {
        let parts: Vec<f32> = scan.split(',').map(|p| p.parse()).collect::<Result<_, _>>()?;
        let (radius, step) = (parts[0], parts[1]);
        let count = (radius / step).round() as i32;
        let mut found = Vec::new();
        for i in -count..=count {
            for j in -count..=count {
                for k in -count..=count {
                    let offset = Vec3::new(i as f32, j as f32, k as f32) * step;
                    if offset.length() > radius + 1.0e-4 {
                        continue;
                    }
                    let position = listener + offset;
                    let scanned = build(position)?;
                    let (index, value) = largest(&scanned.samples);
                    let ratio = value * source.distance(position);
                    found.push((ratio, position, index, scanned.energy));
                }
            }
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (ratio, position, index, energy) in found.iter().take(5) {
            println!(
                "  scan {:.3},{:.3},{:.3}: peak {:.2}x direct at {:.1} ms, energy {:.4e}",
                position.x,
                position.y,
                position.z,
                ratio,
                *index as f32 / rate as f32 * 1000.0,
                energy
            );
        }
        println!("  scanned {} positions", found.len());
    }
    if let Some(path) = get("--output") {
        let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(file, "sample,left,right")?;
        for (index, sample) in ir.samples.iter().enumerate() {
            writeln!(file, "{index},{:e},{:e}", sample.left, sample.right)?;
        }
    }
    Ok(())
}
