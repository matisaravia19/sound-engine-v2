//! Diffraction model evaluation against exact infinite rigid wedges.
//!
//! For a rigid wedge with an infinite edge the exact field is geometric
//! acoustics (the direct sound where visible, one reflection per face where
//! valid) plus one Biot-Tolstoy-Medwin edge term, integrated here along the
//! same finite edge the scene has. The traced IR and the exact response are
//! compared as octave-band levels (mean power over each band) at lit,
//! shadow and reflection-zone positions, and along walks across the shadow
//! and reflection boundaries, where a model must stay continuous. Every seed
//! is scored on its own: a listener hears one trace.
//!
//! Usage: diffraction_eval [--rays N] [--seeds N] [--bounces N]
//!        [--radius M] [--output DIR]
//! Writes DIR/wedge-results.csv and DIR/wedge-summary.json.

use acoustic_fixtures::geometry::{quad, scene_from_walls};
use glam::{Vec3, vec3};
use sound_engine::acoustics::{AcousticPipeline, AcousticPipelineConfig, AcousticQuery};
use sound_engine::core::config::*;
use sound_engine::gpu::backend::VkBackend;
use sound_engine::scene::{DiffractionEdge, SceneDescription, SceneManager};
use sound_engine::{ListenerPose, PointSource};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

const SPEED: f64 = 343.0;
const SAMPLE_RATE: u32 = 48_000;
const IR_SAMPLES: u32 = 12_000;
const EDGE_HALF_LENGTH: f64 = 30.0;
const FACE_LENGTH: f32 = 80.0;
const EDGE_SEGMENTS: usize = 65_536;
const BANDS: [f64; 8] = [62.5, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];
const FREQUENCIES_PER_BAND: usize = 24;

#[derive(Clone, Copy)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    fn add_polar(&mut self, magnitude: f64, phase: f64) {
        self.re += magnitude * phase.cos();
        self.im += magnitude * phase.sin();
    }
    fn power(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// One exact arrival: pressure (already over its length) at its path length.
struct Arrival {
    length: f64,
    pressure: f64,
}

/// A rigid wedge around +Y: the air spans `exterior` radians around +X, from
/// the upper face (angle 0) to the lower face (angle `exterior`).
struct Wedge {
    name: &'static str,
    exterior: f64,
}

impl Wedge {
    fn half(&self) -> f64 {
        0.5 * self.exterior
    }

    /// Point at angle `theta` from the upper face, radius `r`, height `y`.
    fn point(&self, theta: f64, r: f64, y: f64) -> Vec3 {
        let polar = self.half() - theta;
        vec3((r * polar.cos()) as f32, y as f32, (r * polar.sin()) as f32)
    }

    fn scene(&self, radius: f32) -> SceneDescription {
        let h = self.half() as f32;
        let e = EDGE_HALF_LENGTH as f32;
        let upper = vec3(h.cos(), 0.0, h.sin()) * FACE_LENGTH;
        let lower = vec3(h.cos(), 0.0, -h.sin()) * FACE_LENGTH;
        let mut walls = vec![quad(
            vec3(0.0, -e, 0.0),
            vec3(0.0, e, 0.0),
            vec3(upper.x, e, upper.z),
            vec3(upper.x, -e, upper.z),
        )];
        // A thin screen is one plane, reflecting on both sides.
        if self.exterior < 2.0 * PI - 1.0e-6 {
            walls.push(quad(
                vec3(0.0, -e, 0.0),
                vec3(lower.x, -e, lower.z),
                vec3(lower.x, e, lower.z),
                vec3(0.0, e, 0.0),
            ));
        }
        // Rigid faces: reflections are part of the exact answer.
        let mut scene = scene_from_walls(walls, 0.0);
        scene.diffraction_edges.push(DiffractionEdge {
            id: 1,
            start: vec3(0.0, -e, 0.0),
            end: vec3(0.0, e, 0.0),
            bisector_dir: Vec3::X,
            edge_angle_radians: self.exterior as f32,
            diffraction_radius: radius,
        });
        scene
    }

    /// Mirror image of `p` across the face at angle `face` (0 or exterior).
    fn mirror(&self, p: Vec3, face: f64) -> Vec3 {
        let polar = self.half() - face;
        let normal = Vec3::new(-(polar.sin() as f32), 0.0, polar.cos() as f32);
        p - 2.0 * p.dot(normal) * normal
    }

    /// Exact arrivals for source at angle `ts` and receiver at angle `tr`.
    fn exact(&self, ts: f64, source: Vec3, tr: f64, receiver: Vec3) -> Vec<Arrival> {
        let mut arrivals = Vec::new();
        let mut geometric = |from: Vec3| {
            let length = f64::from(from.distance(receiver));
            arrivals.push(Arrival {
                length,
                pressure: 1.0 / length,
            });
        };
        if (ts - tr).abs() < PI {
            geometric(source);
        }
        if ts + tr < PI {
            geometric(self.mirror(source, 0.0));
        }
        if ts + tr > 2.0 * self.exterior - PI {
            geometric(self.mirror(source, self.exterior));
        }
        // BTM edge integral, midpoint rule along the finite edge.
        let nu = PI / self.exterior;
        let rs = f64::from(source.x).hypot(f64::from(source.z));
        let rr = f64::from(receiver.x).hypot(f64::from(receiver.z));
        let step = 2.0 * EDGE_HALF_LENGTH / EDGE_SEGMENTS as f64;
        for segment in 0..EDGE_SEGMENTS {
            let y = -EDGE_HALF_LENGTH + (segment as f64 + 0.5) * step;
            let ys = y - f64::from(source.y);
            let yr = y - f64::from(receiver.y);
            let m = rs.hypot(ys);
            let l = rr.hypot(yr);
            let eta = ((m * l + ys * yr) / (rs * rr)).max(1.0).acosh();
            let mut beta = 0.0;
            for a in [-1.0, 1.0] {
                for b in [-1.0, 1.0] {
                    let phi = nu * (PI + a * ts + b * tr);
                    beta += phi.sin() / ((nu * eta).cosh() - phi.cos());
                }
            }
            arrivals.push(Arrival {
                length: m + l,
                pressure: -nu / (4.0 * PI) * beta * step / (m * l),
            });
        }
        arrivals
    }
}

/// One evaluated receiver.
struct Position {
    wedge: usize,
    label: String,
    group: &'static str,
    source_angle: f64,
    receiver_angle: f64,
    source: Vec3,
    receiver: Vec3,
}

fn positions(wedges: &[Wedge]) -> Vec<Position> {
    let mut out = Vec::new();
    // (wedge, source angle, fixed receiver angles with groups)
    let plans: [(usize, f64, &[(f64, &'static str)]); 3] = [
        (
            0,
            0.35 * PI,
            &[
                (0.3 * PI, "reflection"),
                (0.9 * PI, "lit"),
                (1.45 * PI, "shadow"),
                (1.7 * PI, "shadow"),
            ],
        ),
        (
            1,
            0.25 * PI,
            &[
                (0.4 * PI, "reflection"),
                (0.9 * PI, "lit"),
                (1.35 * PI, "shadow"),
                (1.45 * PI, "shadow"),
            ],
        ),
        (
            2,
            0.1 * PI,
            &[
                (0.5 * PI, "reflection"),
                (0.95 * PI, "lit"),
                (1.14 * PI, "shadow"),
            ],
        ),
    ];
    for (wedge, ts, receivers) in plans {
        let w = &wedges[wedge];
        let source = w.point(ts, 2.5, 0.0);
        let mut push = |tr: f64, group: &'static str, label: String| {
            out.push(Position {
                wedge,
                label,
                group,
                source_angle: ts,
                receiver_angle: tr,
                source,
                receiver: w.point(tr, 3.5, 0.6),
            });
        };
        for &(tr, group) in receivers {
            push(tr, group, format!("{}-{group}-{:.3}pi", w.name, tr / PI));
        }
        // Walks across the shadow boundary (ts + pi) and the upper face's
        // reflection boundary (pi - ts), 10 steps over +-0.34 rad. No step
        // lands on a boundary, where the exact field's jump is undefined.
        if wedge < 2 {
            for (boundary, group) in [(ts + PI, "shadow-walk"), (PI - ts, "reflection-walk")] {
                for step in 0..10 {
                    let tr = boundary + (step as f64 - 4.5) * 0.075;
                    push(tr, group, format!("{}-{group}-{step}", w.name));
                }
            }
        }
    }
    out
}

fn band_frequencies() -> Vec<Vec<f64>> {
    BANDS
        .iter()
        .map(|&center| {
            (0..FREQUENCIES_PER_BAND)
                .map(|i| {
                    let t = (i as f64 + 0.5) / FREQUENCIES_PER_BAND as f64 - 0.5;
                    center * 2f64.powf(t)
                })
                .collect()
        })
        .collect()
}

fn exact_levels(arrivals: &[Arrival], frequencies: &[Vec<f64>]) -> [f64; 8] {
    std::array::from_fn(|band| {
        let mean: f64 = frequencies[band]
            .iter()
            .map(|&f| {
                let k = 2.0 * PI * f / SPEED;
                let mut h = Complex {
                    re: 0.0,
                    im: 0.0,
                };
                for a in arrivals {
                    h.add_polar(a.pressure, -k * a.length);
                }
                h.power()
            })
            .sum::<f64>()
            / frequencies[band].len() as f64;
        10.0 * mean.max(1.0e-30).log10()
    })
}

fn traced_levels(ir: &[f32], frequencies: &[Vec<f64>]) -> [f64; 8] {
    let nonzero: Vec<(f64, f64)> = ir
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != 0.0)
        .map(|(n, v)| (n as f64 / f64::from(SAMPLE_RATE), f64::from(*v)))
        .collect();
    std::array::from_fn(|band| {
        let mean: f64 = frequencies[band]
            .iter()
            .map(|&f| {
                let w = 2.0 * PI * f;
                let mut h = Complex {
                    re: 0.0,
                    im: 0.0,
                };
                for &(t, v) in &nonzero {
                    h.add_polar(v, -w * t);
                }
                h.power()
            })
            .sum::<f64>()
            / frequencies[band].len() as f64;
        10.0 * mean.max(1.0e-30).log10()
    })
}

fn percentile(values: &mut [f64], p: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(f64::total_cmp);
    values[((values.len() - 1) as f64 * p).round() as usize]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut options = BTreeMap::new();
    let mut args = std::env::args().skip(1);
    while let Some(key) = args.next() {
        options.insert(key, args.next().ok_or("missing option value")?);
    }
    let get = |key: &str, default: &str| options.get(key).cloned().unwrap_or(default.to_owned());
    let rays: u32 = get("--rays", "1048576").parse()?;
    let seeds: u32 = get("--seeds", "3").parse()?;
    let bounces: u32 = get("--bounces", "2").parse()?;
    let radius: f32 = get("--radius", "1.25").parse()?;
    let output = PathBuf::from(get("--output", "output/diffraction-eval"));
    std::fs::create_dir_all(&output)?;

    let wedges = [
        Wedge {
            name: "screen",
            exterior: 2.0 * PI,
        },
        Wedge {
            name: "corner270",
            exterior: 1.5 * PI,
        },
        Wedge {
            name: "wedge210",
            exterior: 210f64.to_radians(),
        },
    ];
    let positions = positions(&wedges);
    let frequencies = band_frequencies();
    let gpu = VkBackend::new()?;

    let exact: Vec<[f64; 8]> = positions
        .iter()
        .map(|p| {
            let w = &wedges[p.wedge];
            exact_levels(
                &w.exact(p.source_angle, p.source, p.receiver_angle, p.receiver),
                &frequencies,
            )
        })
        .collect();

    // traced[seed][position]
    let mut traced = Vec::new();
    let mut trace_ms = Vec::new();
    let mut peak_ratio: f64 = 0.0;
    for seed in 0..seeds {
        let pipeline = AcousticPipeline::new(
            &gpu,
            AcousticPipelineConfig {
                sound: SoundConfig {
                    output_channels: OutputChannels::Mono,
                    sample_rate: SAMPLE_RATE,
                    ir_num_samples: IR_SAMPLES,
                },
                tracing: AcousticsConfig {
                    listener_ray_count: rays,
                    max_bounces: bounces,
                    minimum_throughput: 0.0,
                    sampling_seed: 7 + seed,
                    air: None,
                    band_count: 8,
                },
                head_model: HeadModelConfig::default(),
            },
        )?;
        let mut levels = Vec::new();
        let mut scenes: BTreeMap<usize, SceneManager> = BTreeMap::new();
        for p in &positions {
            let scene = scenes.entry(p.wedge).or_insert_with(|| {
                let mut manager = SceneManager::new();
                manager
                    .load(wedges[p.wedge].scene(radius))
                    .expect("valid wedge scene");
                manager
            });
            let query = AcousticQuery {
                query_id: 0,
                source: PointSource::new(p.source),
                listener: ListenerPose::new(p.receiver, Vec3::X, Vec3::Y),
            };
            let started = Instant::now();
            let ir = pipeline.build_ir(&gpu, scene, query)?;
            trace_ms.push(started.elapsed().as_secs_f64() * 1000.0);
            let samples: Vec<f32> = ir.samples.iter().map(|s| s.left).collect();
            if samples.iter().any(|v| !v.is_finite()) {
                return Err("non-finite traced IR".into());
            }
            // Largest single sample relative to the free-field direct amplitude.
            let direct = 1.0 / f64::from(p.source.distance(p.receiver));
            let peak = samples.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            peak_ratio = peak_ratio.max(f64::from(peak) / direct);
            levels.push(traced_levels(&samples, &frequencies));
        }
        traced.push(levels);
        eprintln!("seed {} done", 7 + seed);
    }

    // Per-position CSV.
    let mut csv = std::io::BufWriter::new(std::fs::File::create(output.join("wedge-results.csv"))?);
    writeln!(
        csv,
        "label,group,receiver_angle_pi,seed,band_hz,exact_db,traced_db,error_db"
    )?;
    for (i, p) in positions.iter().enumerate() {
        for (s, levels) in traced.iter().enumerate() {
            for band in 0..8 {
                writeln!(
                    csv,
                    "{},{},{:.4},{},{},{:.3},{:.3},{:.3}",
                    p.label,
                    p.group,
                    p.receiver_angle / PI,
                    7 + s,
                    BANDS[band],
                    exact[i][band],
                    levels[i][band],
                    levels[i][band] - exact[i][band]
                )?;
            }
        }
    }

    // Accuracy per group, every trace and band on its own.
    let mut summary = String::from("{\n");
    let mut groups: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut all = Vec::new();
    for (i, p) in positions.iter().enumerate() {
        for levels in &traced {
            for band in 0..8 {
                let e = (levels[i][band] - exact[i][band]).abs();
                groups.entry(p.group).or_default().push(e);
                all.push(e);
            }
        }
    }
    let stat = |name: &str, values: &mut Vec<f64>, summary: &mut String| {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let p95 = percentile(values, 0.95);
        let max = percentile(values, 1.0);
        println!("{name:>16}: mean |error| {mean:6.2} dB, p95 {p95:6.2} dB, max {max:6.2} dB");
        let _ = writeln!(
            summary,
            "  \"{name}\": {{\"mean_abs_db\": {mean:.3}, \"p95_abs_db\": {p95:.3}, \"max_abs_db\": {max:.3}}},"
        );
    };
    stat("all", &mut all, &mut summary);
    for (name, values) in groups.iter_mut() {
        stat(name, values, &mut summary);
    }

    // Per-band mean error (signed), to see low/high frequency bias.
    let mut band_bias = [0.0; 8];
    let mut count = 0.0;
    for (i, _) in positions.iter().enumerate() {
        for levels in &traced {
            for band in 0..8 {
                band_bias[band] += levels[i][band] - exact[i][band];
            }
            count += 1.0;
        }
    }
    let band_bias = band_bias.map(|b| b / count);
    println!("signed mean error per band (62.5 Hz..8 kHz): {band_bias:.2?}");
    let _ = writeln!(
        summary,
        "  \"band_bias_db\": {:?},",
        band_bias.map(|b| (b * 1000.0).round() / 1000.0)
    );

    // Seed spread: max minus min level over seeds, per position and band.
    let mut spreads = Vec::new();
    for i in 0..positions.len() {
        for band in 0..8 {
            let values: Vec<f64> = traced.iter().map(|l| l[i][band]).collect();
            let max = values.iter().cloned().fold(f64::MIN, f64::max);
            let min = values.iter().cloned().fold(f64::MAX, f64::min);
            spreads.push(max - min);
        }
    }
    let spread_median = percentile(&mut spreads.clone(), 0.5);
    let spread_max = percentile(&mut spreads, 1.0);
    println!("seed spread: median {spread_median:.2} dB, max {spread_max:.2} dB");

    // Boundary continuity: along each walk, the largest step between
    // neighbouring receivers beyond the exact step, per trace and band.
    let mut excess = Vec::new();
    let walks: BTreeMap<(usize, &str), Vec<usize>> = positions
        .iter()
        .enumerate()
        .filter(|(_, p)| p.group.ends_with("walk"))
        .fold(BTreeMap::new(), |mut map, (i, p)| {
            map.entry((p.wedge, p.group))
                .or_insert_with(Vec::new)
                .push(i);
            map
        });
    for indices in walks.values() {
        for levels in &traced {
            for band in 0..8 {
                for pair in indices.windows(2) {
                    let traced_step = levels[pair[1]][band] - levels[pair[0]][band];
                    let exact_step = exact[pair[1]][band] - exact[pair[0]][band];
                    excess.push((traced_step - exact_step).abs());
                }
            }
        }
    }
    let excess_max = percentile(&mut excess.clone(), 1.0);
    let excess_p95 = percentile(&mut excess, 0.95);
    println!("boundary walk step excess: p95 {excess_p95:.2} dB, max {excess_max:.2} dB");
    let median_ms = percentile(&mut trace_ms, 0.5);
    println!("largest sample / direct amplitude: {peak_ratio:.2}; median build {median_ms:.1} ms");
    let _ = writeln!(
        summary,
        "  \"seed_spread_db\": {{\"median\": {spread_median:.3}, \"max\": {spread_max:.3}}},\n  \"walk_step_excess_db\": {{\"p95\": {excess_p95:.3}, \"max\": {excess_max:.3}}},\n  \"peak_over_direct\": {peak_ratio:.3},\n  \"median_build_ms\": {median_ms:.2},\n  \"rays\": {rays}, \"bounces\": {bounces}, \"radius\": {radius}, \"seeds\": {seeds}\n}}"
    );
    std::fs::write(output.join("wedge-summary.json"), summary)?;
    Ok(())
}
