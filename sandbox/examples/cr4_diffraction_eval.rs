//! CR4 (BRAS auditorium) with the sandbox's inferred edges: per-pair IRs for
//! comparison with the measured responses, plus spike and timing metrics.
//!
//! Usage: cr4_diffraction_eval [--rays N] [--bounces N] [--seeds N]
//!        [--rate HZ] [--seconds S] [--no-edges] [--output DIR]
//! Writes DIR/{case}-seed{seed}.f32 (mono, little-endian), DIR/runs.csv
//! and DIR/cr4-summary.json. Seeds start at 7, as the BRAS reports expect.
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
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut options = BTreeMap::new();
    let mut flags = Vec::new();
    let mut args = std::env::args().skip(1).peekable();
    while let Some(key) = args.next() {
        if key == "--no-edges" {
            flags.push(key);
            continue;
        }
        options.insert(key, args.next().ok_or("missing option value")?);
    }
    let get = |key: &str, default: &str| options.get(key).cloned().unwrap_or(default.to_owned());
    let rays: u32 = get("--rays", "1000000").parse()?;
    let bounces: u32 = get("--bounces", "3").parse()?;
    let seeds: u32 = get("--seeds", "3").parse()?;
    let rate: u32 = get("--rate", "44100").parse()?;
    let seconds: f32 = get("--seconds", "1.0").parse()?;
    let edges = !flags.iter().any(|f| f == "--no-edges");
    let output = PathBuf::from(get("--output", "output/cr4-diffraction-eval"));
    std::fs::create_dir_all(&output)?;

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
                .unwrap();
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
        let air: Vec<Vec3> = pairs.iter().flat_map(|p| [p.source, p.listener]).collect();
        description.diffraction_edges = diffraction::infer(&triangles, &air);
    }
    eprintln!("edges: {}", description.diffraction_edges.len());

    let gpu = VkBackend::new()?;
    let mut scene = SceneManager::new();
    scene.load(description)?;
    let mut log = std::io::BufWriter::new(std::fs::File::create(output.join("runs.csv"))?);
    writeln!(
        log,
        "case,seed,rays,bounces,seconds,cold_ms,warm_median_ms,warm_max_ms,nonzero_samples,peak,peak_over_direct,energy_db"
    )?;
    let mut worst_peak: f64 = 0.0;
    let mut builds = Vec::new();
    for seed in 7..7 + seeds {
        let pipeline = AcousticPipeline::new(
            &gpu,
            AcousticPipelineConfig {
                sound: SoundConfig {
                    output_channels: OutputChannels::Mono,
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
        for (index, pair) in pairs.iter().enumerate() {
            let query = AcousticQuery {
                query_id: index as u32,
                source: PointSource::new(pair.source),
                listener: ListenerPose::new(pair.listener, -Vec3::X, Vec3::Y),
            };
            let mut times = Vec::new();
            let mut ir = None;
            for _ in 0..3 {
                let started = Instant::now();
                ir = Some(pipeline.build_ir(&gpu, &mut scene, query)?);
                times.push(started.elapsed().as_secs_f64() * 1000.0);
            }
            let cold = times.remove(0);
            times.sort_by(f64::total_cmp);
            builds.push(times[0]);
            let ir = ir.unwrap();
            let samples: Vec<f32> = ir.samples.iter().map(|s| s.left).collect();
            if samples.iter().any(|v| !v.is_finite()) {
                return Err("non-finite IR".into());
            }
            let direct = 1.0 / f64::from(pair.source.distance(pair.listener));
            let peak = samples.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            let energy: f64 = samples.iter().map(|v| f64::from(*v).powi(2)).sum();
            worst_peak = worst_peak.max(f64::from(peak) / direct);
            let mut file = std::io::BufWriter::new(std::fs::File::create(
                output.join(format!("{}-seed{seed}.f32", pair.name)),
            )?);
            for v in &samples {
                file.write_all(&v.to_le_bytes())?;
            }
            writeln!(
                log,
                "{},{seed},{rays},{bounces},{seconds},{cold:.3},{:.3},{:.3},{},{peak},{:.4},{:.3}",
                pair.name,
                times[0],
                times[times.len() - 1],
                samples.iter().filter(|v| **v != 0.0).count(),
                f64::from(peak) / direct,
                10.0 * energy.max(1e-30).log10()
            )?;
        }
        eprintln!("seed {seed} done");
    }
    builds.sort_by(f64::total_cmp);
    let median = builds[builds.len() / 2];
    println!("worst peak / direct amplitude {worst_peak:.2}; median build {median:.1} ms");
    std::fs::write(
        output.join("cr4-summary.json"),
        format!(
            "{{\"peak_over_direct\": {worst_peak:.4}, \"median_build_ms\": {median:.3}, \"rays\": {rays}, \"bounces\": {bounces}, \"edges\": {edges}}}\n"
        ),
    )?;
    Ok(())
}
