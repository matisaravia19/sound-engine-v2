//! Double diffraction evaluation against a second-order BTM reference.
//!
//! Two parallel thin rigid screens (wedge angle 2 PI, both faces rigid) with
//! parallel edges along Y. The source sees only the first edge and the
//! receiver only the second one, so the only path is S -> edge 1 -> edge 2 ->
//! R. The reference is the second-order Biot-Tolstoy-Medwin integral
//!
//!   H(f) = nu1 nu2 / (16 PI^2) * sum over (y1, y2) of
//!          beta1 * beta2 / (m n l) * exp(-j k (m + n + l)) dy1 dy2
//!
//! with m = |S - P1|, n = |P1 - P2|, l = |P2 - R|, beta1 the directivity of
//! edge 1 between S and P2 and beta2 that of edge 2 between P1 and R. It is
//! evaluated on a non-uniform (sinh) grid concentrated at the stationary
//! point, at two resolutions to show convergence, and its first-order twin
//! (same grid and summation code) is checked against the midpoint reference
//! of `diffraction_eval`. Higher orders (reflections between the two screens)
//! are not part of the reference.
//!
//! A second family checks sound that bends and then reflects: one thin
//! screen standing on a rigid floor, against the four first-order edge terms
//! of the source and receiver and their floor images (the double diffraction
//! under the mirrored screen, 2h away, is neglected).
//!
//! Traced and reference IRs are compared as octave-band levels (mean power
//! over 24 log-spaced frequencies per band), relative to the free-field
//! direct sound at |S - R|. Every seed is scored on its own.
//!
//! Usage: double_diffraction_eval [--rays N] [--seeds N] [--bounces N]
//!        [--radius M[,M...]] [--only NAME] [--grid-ds D] [--phase-step RAD] [--skip-trace]
//!        [--output DIR]
//! Writes DIR/double-diffraction-reference.csv, DIR/double-diffraction-results.csv
//! and DIR/double-diffraction-summary.json.

use acoustic_fixtures::geometry::{quad_x, quad_z, scene_from_walls};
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
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const SPEED: f64 = 343.0;
const SAMPLE_RATE: u32 = 48_000;
const IR_SAMPLES: u32 = 12_000;
const EDGE_HALF_LENGTH: f64 = 30.0;
const SCREEN_DEPTH: f64 = 30.0;
const BANDS: [f64; 8] = [62.5, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];
const FREQUENCIES_PER_BAND: usize = 24;
/// Thin screen: wedge angle 2 PI, nu = PI / (2 PI).
const NU: f64 = 0.5;

type P3 = [f64; 3];

fn dist(a: P3, b: P3) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Two screens in the planes x = 0 (top at z = 0) and x = `spacing` (top at
/// z = `top2`), both hanging down `SCREEN_DEPTH`, edges along Y; or, when
/// `floor` is `Some(h)`, one screen in x = 0 from the rigid floor z = 0 up to
/// its edge at z = h (`spacing` and `top2` unused).
struct Case {
    name: &'static str,
    floor: Option<f64>,
    spacing: f64,
    top2: f64,
    source: P3,
    receiver: P3,
}

impl Case {
    fn edge1(&self) -> (f64, f64) {
        (0.0, 0.0)
    }
    fn edge2(&self) -> (f64, f64) {
        (self.spacing, self.top2)
    }

    fn scene(&self, radius: f32) -> SceneDescription {
        let e = EDGE_HALF_LENGTH as f32;
        if let Some(h) = self.floor {
            let walls = vec![
                quad_x(0.0, -e, e, 0.0, h as f32),
                quad_z(0.0, -100.0, 100.0, -100.0, 100.0),
            ];
            let mut scene = scene_from_walls(walls, 0.0);
            scene.diffraction_edges.push(DiffractionEdge {
                id: 1,
                start: vec3(0.0, -e, h as f32),
                end: vec3(0.0, e, h as f32),
                bisector_dir: Vec3::Z,
                edge_angle_radians: (2.0 * PI) as f32,
                diffraction_radius: radius,
            });
            return scene;
        }
        let d = SCREEN_DEPTH as f32;
        let walls = vec![
            quad_x(0.0, -e, e, -d, 0.0),
            quad_x(self.spacing as f32, -e, e, -d, self.top2 as f32),
        ];
        let mut scene = scene_from_walls(walls, 0.0);
        for (id, (x, z)) in [(1, self.edge1()), (2, self.edge2())] {
            scene.diffraction_edges.push(DiffractionEdge {
                id,
                start: vec3(x as f32, -e, z as f32),
                end: vec3(x as f32, e, z as f32),
                bisector_dir: Vec3::Z,
                edge_angle_radians: (2.0 * PI) as f32,
                diffraction_radius: radius,
            });
        }
        scene
    }

    /// True if the open segment a-b crosses a screen (screens are the finite
    /// rectangles |y| <= 30, top >= z >= top - 30 in their planes).
    fn blocked(&self, a: P3, b: P3) -> bool {
        for (x, top) in [(0.0, 0.0), (self.spacing, self.top2)] {
            let t = (x - a[0]) / (b[0] - a[0]);
            if t <= 1.0e-9 || t >= 1.0 - 1.0e-9 {
                continue;
            }
            let y = a[1] + t * (b[1] - a[1]);
            let z = a[2] + t * (b[2] - a[2]);
            if y.abs() <= EDGE_HALF_LENGTH && z <= top && z >= top - SCREEN_DEPTH {
                return true;
            }
        }
        false
    }

    /// Floor cases: the reference as four first-order top-edge terms, for
    /// (S, R), (S', R), (S, R') and (S', R') with ' the mirror image in the
    /// floor. `height` replaces the screen height (to estimate the neglected
    /// double diffraction across the mirrored screen).
    fn floor_integrals(&self, height: f64) -> Vec<Integral<'static>> {
        let mirror = |p: P3| [p[0], p[1], -p[2]];
        let edge = (0.0, height);
        let mut out = Vec::new();
        for s in [self.source, mirror(self.source)] {
            for r in [self.receiver, mirror(self.receiver)] {
                let (ts, rs) = polar(edge, s);
                let (tr, rr) = polar(edge, r);
                out.push(single_integral((ts, rs, s[1]), (tr, rr, r[1])));
            }
        }
        out
    }

    fn integrals(&self) -> Vec<Integral<'_>> {
        match self.floor {
            Some(h) => self.floor_integrals(h),
            None => vec![double_integral(self)],
        }
    }

    /// Floor cases: asserts that every image path (S or S' to R or R') is
    /// cut by the mirrored screen (the screen from -h to h), while S and R
    /// are above the floor and see the edge.
    fn check_floor(&self) -> f64 {
        let h = self.floor.unwrap();
        let cut = |a: P3, b: P3| {
            let t = (0.0 - a[0]) / (b[0] - a[0]);
            let z = a[2] + t * (b[2] - a[2]);
            t > 0.0 && t < 1.0 && z.abs() <= h
        };
        let mirror = |p: P3| [p[0], p[1], -p[2]];
        for s in [self.source, mirror(self.source)] {
            for r in [self.receiver, mirror(self.receiver)] {
                assert!(cut(s, r), "{}: an image path avoids the screen", self.name);
            }
        }
        assert!(self.source[2] > 0.0 && self.source[2] < h && self.receiver[2] > 0.0 && self.receiver[2] < h);
        assert!(self.source[0] < 0.0 && self.receiver[0] > 0.0);
        // Smallest angle between the receiver and the screen plane seen from the edge.
        let a = (self.receiver[2] - h).atan2(self.receiver[0]).abs();
        (PI / 2.0 - a).to_degrees()
    }

    /// Asserts that the only path is S -> edge 1 -> edge 2 -> R and returns
    /// the angle (degrees) by which R lies inside edge 2's shadow, seen along
    /// the line edge 1 -> edge 2.
    fn check_only_double_path(&self) -> f64 {
        let (x1, z1) = self.edge1();
        let (x2, z2) = self.edge2();
        let [s, r] = [self.source, self.receiver];
        assert!(self.blocked(s, r), "{}: S sees R", self.name);
        for y in [-EDGE_HALF_LENGTH, 0.0, EDGE_HALF_LENGTH, r[1]] {
            let p1 = [x1, y, z1];
            let p2 = [x2, y, z2];
            assert!(!self.blocked(s, p1), "{}: S cannot reach edge 1", self.name);
            assert!(self.blocked(s, p2), "{}: S sees edge 2", self.name);
            assert!(self.blocked(p1, r), "{}: R sees edge 1", self.name);
            assert!(!self.blocked(p2, r), "{}: R cannot reach edge 2", self.name);
            assert!(!self.blocked(p1, p2), "{}: edges do not see each other", self.name);
        }
        // Shadow margin at edge 2: angle between the extension of the line
        // edge 1 -> edge 2 and the direction edge 2 -> R, in the XZ plane.
        let a1 = (z2 - z1).atan2(x2 - x1);
        let a2 = (r[2] - z2).atan2(r[0] - x2);
        (a1 - a2).to_degrees()
    }
}

fn cases() -> Vec<Case> {
    let base = |name, spacing: f64| Case {
        name,
        floor: None,
        spacing,
        top2: 0.0,
        source: [-2.0, 0.0, -1.0],
        receiver: [spacing + 2.0, 0.0, -1.0],
    };
    let mut oblique = base("oblique", 1.0);
    oblique.receiver[1] = 3.0;
    // R 1.5 degrees below the line edge 1 -> edge 2 as seen from edge 2.
    let mut grazing = base("grazing", 1.0);
    grazing.top2 = -0.5;
    let line = (-0.5f64).atan2(1.0);
    grazing.receiver[2] = grazing.top2 + 2.0 * (line - 1.5f64.to_radians()).tan();
    let mut deep = base("deep", 1.0);
    deep.source[2] = -4.0;
    deep.receiver[2] = -4.0;
    vec![
        base("equal", 1.0),
        base("thick-0.25", 0.25),
        base("far-5", 5.0),
        oblique,
        grazing,
        deep,
    ]
}

/// Height of the floor-screen edge.
const FLOOR_SCREEN_HEIGHT: f64 = 3.0;

/// One thin screen of height `FLOOR_SCREEN_HEIGHT` on a rigid floor, S and R
/// low on either side: all sound goes over the edge.
fn floor_cases() -> Vec<Case> {
    let case = |name, source: P3, receiver: P3| Case {
        name,
        floor: Some(FLOOR_SCREEN_HEIGHT),
        spacing: 0.0,
        top2: 0.0,
        source,
        receiver,
    };
    vec![
        case("floor-a", [-2.0, 0.0, 0.5], [2.0, 0.0, 0.5]),
        case("floor-b-lowS", [-2.0, 0.0, 0.05], [2.0, 0.0, 1.5]),
        case("floor-c-far6", [-2.0, 0.0, 0.5], [6.0, 0.0, 0.5]),
        case("floor-d-oblique", [-2.0, 0.0, 0.5], [2.0, 3.0, 0.5]),
    ]
}

/// Angle around a screen edge at (ex, ez), from the face (pointing -Z)
/// through the air, and the radius in the XZ plane. Matches the engine's
/// `edgeCoordinates` for bisector +Z and edge direction +Y.
fn polar(edge: (f64, f64), p: P3) -> (f64, f64) {
    let (dx, dz) = (p[0] - edge.0, p[2] - edge.1);
    (dx.atan2(dz) + PI, dx.hypot(dz))
}

/// BTM directivity beta of an edge element for end angles `ta`, `tb` and
/// `x` = cosh(eta) of the element.
fn beta(ta: f64, tb: f64, x: f64) -> f64 {
    let eta = x.max(1.0).acosh();
    let c = (NU * eta).cosh();
    let mut sum = 0.0;
    for a in [-1.0, 1.0] {
        for b in [-1.0, 1.0] {
            let phi = NU * (PI + a * ta + b * tb);
            sum += phi.sin() / (c - phi.cos());
        }
    }
    sum
}

type Grid = Vec<(f64, f64)>;

/// Midpoint nodes (position, width) on [lo, hi]. The step is
/// min(ds * sqrt(a^2 + u^2), dmax) with u the distance to the stationary
/// point `center`: sinh-like (dense at the apex, where the field is
/// built) close to it, and capped by `dmax` so that the phase of the
/// highest frequency never advances more than about a radian per node, which
/// keeps the far edge from aliasing.
fn adaptive_grid(center: f64, a: f64, ds: f64, dmax: f64) -> Grid {
    let step = |u: f64| (ds * a.hypot(u)).min(dmax);
    let mut nodes = Vec::new();
    let mut b = -EDGE_HALF_LENGTH;
    while b < EDGE_HALF_LENGTH {
        let h = step(b + 0.5 * step(b - center) - center).min(EDGE_HALF_LENGTH - b);
        nodes.push((b + 0.5 * h, h));
        b += h;
    }
    nodes
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// Grid density: `ds` is the sinh step per unit of distance, `phase_step`
/// the largest phase advance (rad) per node of the band's top frequency.
#[derive(Clone, Copy)]
struct Resolution {
    ds: f64,
    phase_step: f64,
}

impl Resolution {
    fn refined(self, factor: f64) -> Self {
        Self {
            ds: self.ds / factor,
            phase_step: self.phase_step / factor,
        }
    }
    fn grid(self, center: f64, k_top: f64) -> Grid {
        adaptive_grid(center, 0.05, self.ds, self.phase_step / k_top)
    }
}

/// A BTM integral over one or two edge coordinates: `at(y1, y2)` gives the
/// path length and weight (without grid widths); `centers` are the stationary
/// coordinates where the grids concentrate. First-order integrals ignore y2.
struct Integral<'a> {
    centers: (f64, f64),
    at: Box<dyn Fn(f64, f64) -> (f64, f64) + Sync + 'a>,
    second_axis: bool,
}

/// Octave band levels (dB, absolute: direct sound = 1 / R) of
/// H(f) = sum w exp(-j k L), mean power over each band's frequencies. The
/// grid is rebuilt per band for its top frequency; the sums stream over the
/// grid instead of storing the samples.
fn reference_levels(integrals: &[Integral], resolution: Resolution, frequencies: &[Vec<f64>]) -> [f64; 8] {
    std::array::from_fn(|band| {
        let ks: Vec<f64> = frequencies[band].iter().map(|f| 2.0 * PI * f / SPEED).collect();
        let k_top = 2.0 * PI * BANDS[band] * 2f64.sqrt() / SPEED;
        let total = Mutex::new((vec![0.0; ks.len()], vec![0.0; ks.len()]));
        // Terms of one reference add coherently before the power is taken.
        for integral in integrals {
        let rows = resolution.grid(integral.centers.0, k_top);
        let cols = if integral.second_axis {
            resolution.grid(integral.centers.1, k_top)
        } else {
            vec![(0.0, 1.0)]
        };
        let next = AtomicUsize::new(0);
        const BLOCK: usize = 8;
        std::thread::scope(|scope| {
            for _ in 0..threads() {
                scope.spawn(|| {
                    let mut re = vec![0.0; ks.len()];
                    let mut im = vec![0.0; ks.len()];
                    loop {
                        let start = next.fetch_add(BLOCK, Ordering::Relaxed);
                        if start >= rows.len() {
                            break;
                        }
                        for &(y1, w1) in &rows[start..(start + BLOCK).min(rows.len())] {
                            for &(y2, w2) in &cols {
                                let (length, w) = (integral.at)(y1, y2);
                                let w = w * w1 * w2;
                                for (i, &k) in ks.iter().enumerate() {
                                    let (s, c) = (k * length).sin_cos();
                                    re[i] += w * c;
                                    im[i] -= w * s;
                                }
                            }
                        }
                    }
                    let mut total = total.lock().unwrap();
                    for i in 0..ks.len() {
                        total.0[i] += re[i];
                        total.1[i] += im[i];
                    }
                });
            }
        });
        }
        let (re, im) = total.into_inner().unwrap();
        let mean = (0..ks.len()).map(|i| re[i] * re[i] + im[i] * im[i]).sum::<f64>() / ks.len() as f64;
        10.0 * mean.max(1.0e-30).log10()
    })
}

/// Second-order integral S -> edge 1 -> edge 2 -> R.
fn double_integral(case: &Case) -> Integral<'_> {
    let (s, r) = (case.source, case.receiver);
    let (e1, e2) = (case.edge1(), case.edge2());
    let (th_s, r_s) = polar(e1, s);
    let (th_p2, r_p2) = polar(e1, [e2.0, 0.0, e2.1]);
    let (th_p1, r_p1) = polar(e2, [e1.0, 0.0, e1.1]);
    let (th_r, r_r) = polar(e2, r);
    // Straight line in the unfolded picture: the stationary edge points split
    // the Y travel in proportion to the in-plane leg lengths.
    let total = r_s + r_p2 + r_r;
    let centers = (
        s[1] + (r[1] - s[1]) * r_s / total,
        s[1] + (r[1] - s[1]) * (r_s + r_p2) / total,
    );
    let scale = NU * NU / (16.0 * PI * PI);
    Integral {
        centers,
        second_axis: true,
        at: Box::new(move |y1, y2| {
            let p1 = [e1.0, y1, e1.1];
            let p2 = [e2.0, y2, e2.1];
            let m = dist(s, p1);
            let n = dist(p1, p2);
            let l = dist(p2, r);
            let x1 = (m * n + (y1 - s[1]) * (y1 - y2)) / (r_s * r_p2);
            let x2 = (n * l + (y2 - y1) * (y2 - r[1])) / (r_p1 * r_r);
            let w = scale * beta(th_s, th_p2, x1) * beta(th_p1, th_r, x2) / (m * n * l);
            (m + n + l, w)
        }),
    }
}

/// First-order integral over one edge of a screen: end angles, in-plane
/// radii and axial positions as in `diffraction_eval`.
fn single_integral((ta, ra, ya): (f64, f64, f64), (tb, rb, yb): (f64, f64, f64)) -> Integral<'static> {
    Integral {
        centers: (ya + (yb - ya) * ra / (ra + rb), 0.0),
        second_axis: false,
        at: Box::new(move |y, _| {
            let m = ra.hypot(y - ya);
            let l = rb.hypot(y - yb);
            let x = (m * l + (y - ya) * (y - yb)) / (ra * rb);
            (m + l, -NU / (4.0 * PI) * beta(ta, tb, x) / (m * l))
        }),
    }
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
                let (mut re, mut im) = (0.0, 0.0);
                for &(t, v) in &nonzero {
                    re += v * (w * t).cos();
                    im -= v * (w * t).sin();
                }
                re * re + im * im
            })
            .sum::<f64>()
            / frequencies[band].len() as f64;
        10.0 * mean.max(1.0e-30).log10()
    })
}

/// First-order BTM of `diffraction_eval` (midpoint rule, 65536 uniform
/// segments, its own beta code) for a screen: edge term only.
fn baseline_first_order(ts: f64, rs: f64, ys: f64, tr: f64, rr: f64, yr: f64, f: &[Vec<f64>]) -> [f64; 8] {
    const SEGMENTS: usize = 65_536;
    let step = 2.0 * EDGE_HALF_LENGTH / SEGMENTS as f64;
    let arrivals: Vec<(f64, f64)> = (0..SEGMENTS)
        .map(|i| {
            let y = -EDGE_HALF_LENGTH + (i as f64 + 0.5) * step;
            let (ysd, yrd) = (y - ys, y - yr);
            let m = rs.hypot(ysd);
            let l = rr.hypot(yrd);
            let eta = ((m * l + ysd * yrd) / (rs * rr)).max(1.0).acosh();
            let mut b = 0.0;
            for a in [-1.0, 1.0] {
                for c in [-1.0, 1.0] {
                    let phi = NU * (PI + a * ts + c * tr);
                    b += phi.sin() / ((NU * eta).cosh() - phi.cos());
                }
            }
            (m + l, -NU / (4.0 * PI) * b * step / (m * l))
        })
        .collect();
    std::array::from_fn(|band| {
        let mean = f[band]
            .iter()
            .map(|&freq| {
                let k = 2.0 * PI * freq / SPEED;
                let (mut re, mut im) = (0.0, 0.0);
                for &(length, p) in &arrivals {
                    re += p * (k * length).cos();
                    im -= p * (k * length).sin();
                }
                re * re + im * im
            })
            .sum::<f64>()
            / f[band].len() as f64;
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
        if key == "--skip-trace" {
            options.insert(key, String::new());
        } else {
            options.insert(key, args.next().ok_or("missing option value")?);
        }
    }
    let get = |key: &str, default: &str| options.get(key).cloned().unwrap_or(default.to_owned());
    let rays: u32 = get("--rays", "1048576").parse()?;
    let seeds: u32 = get("--seeds", "3").parse()?;
    let bounces: u32 = get("--bounces", "4").parse()?;
    let radii: Vec<f32> = get("--radius", "1.25,0.2")
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let resolution = Resolution {
        ds: get("--grid-ds", "0.02").parse()?,
        phase_step: get("--phase-step", "2.0").parse()?,
    };
    let refinement = 1.5;
    let skip_trace = options.contains_key("--skip-trace");
    let output = PathBuf::from(get("--output", "output/double-diffraction"));
    std::fs::create_dir_all(&output)?;
    let started = Instant::now();

    let mut cases = cases();
    cases.extend(floor_cases());
    if let Some(only) = options.get("--only") {
        cases.retain(|c| c.name.contains(only.as_str()));
    }
    let frequencies = band_frequencies();

    // Geometry: only the double path exists.
    for c in &cases {
        if c.floor.is_some() {
            let margin = c.check_floor();
            println!("{:>15}: every image path is cut by the screen; R {margin:.1} deg below the edge plane", c.name);
        } else {
            let margin = c.check_only_double_path();
            println!("{:>15}: only double path; R {margin:.2} deg inside edge 2's shadow", c.name);
        }
    }

    // Sanity check: the first-order twin of the integrator against the
    // midpoint reference of diffraction_eval (screen, shadow positions).
    println!("\nfirst-order check (same grid/sum code vs diffraction_eval midpoint), dB difference per band");
    let mut sanity_max: f64 = 0.0;
    for tr in [1.45 * PI, 1.7 * PI] {
        let ts = 0.35 * PI;
        let (rs, ys, rr, yr) = (2.5, 0.0, 3.5, 0.6);
        let base = baseline_first_order(ts, rs, ys, tr, rr, yr, &frequencies);
        let mine = reference_levels(
            &[single_integral((ts, rs, ys), (tr, rr, yr))],
            resolution,
            &frequencies,
        );
        let diff: Vec<f64> = (0..8).map(|b| mine[b] - base[b]).collect();
        sanity_max = diff.iter().fold(sanity_max, |m, d| m.max(d.abs()));
        println!("  receiver {:.2} pi: {:.3?}", tr / PI, diff);
    }
    println!("  largest |difference|: {sanity_max:.3} dB");

    // Reference at two resolutions.
    println!("\nreference level relative to free-field direct at |S-R| (dB), bands 62.5 Hz .. 8 kHz");
    let integrals: Vec<Vec<Integral>> = cases.iter().map(Case::integrals).collect();
    let mut reference_rel: Vec<[f64; 8]> = Vec::new();
    let mut convergence: Vec<f64> = Vec::new();
    let mut ref_csv = String::from("case,band_hz,reference_db,reference_rel_db,coarse_rel_db,difference_db\n");
    for (ci, c) in cases.iter().enumerate() {
        let t = Instant::now();
        let gain = 20.0 * dist(c.source, c.receiver).log10();
        let coarse = reference_levels(&integrals[ci], resolution, &frequencies);
        // Floor cases: change from raising the screen to twice its height,
        // an indication of the neglected double diffraction across the
        // mirrored screen (it falls off quickly with the screen height).
        if c.floor.is_some() {
            let tall = reference_levels(&c.floor_integrals(2.0 * FLOOR_SCREEN_HEIGHT), resolution, &frequencies);
            let gain = 20.0 * dist(c.source, c.receiver).log10();
            let delta: Vec<f64> = (0..8).map(|b| tall[b] + gain - (coarse[b] + gain)).collect();
            println!("{:>15}: level change with screen 2x higher: {:.2?}", c.name, delta);
        }
        let fine = reference_levels(&integrals[ci], resolution.refined(refinement), &frequencies);
        let rel: [f64; 8] = std::array::from_fn(|b| fine[b] + gain);
        let worst = (0..8).map(|b| (fine[b] - coarse[b]).abs()).fold(0.0, f64::max);
        println!("{:>15}: {:6.1?}  (grid x1 vs x{refinement}: max diff {worst:.3} dB, {:.1}s)", c.name, rel, t.elapsed().as_secs_f64());
        for b in 0..8 {
            let _ = writeln!(
                ref_csv,
                "{},{},{:.3},{:.3},{:.3},{:.4}",
                c.name, BANDS[b], fine[b], rel[b], coarse[b] + gain, fine[b] - coarse[b]
            );
        }
        convergence.push(worst);
        reference_rel.push(rel);
    }
    let conv_max = convergence.iter().cloned().fold(0.0, f64::max);
    println!("reference convergence: largest band difference {conv_max:.3} dB");
    std::fs::write(output.join("double-diffraction-reference.csv"), ref_csv)?;
    let reference_time = started.elapsed().as_secs_f64();

    let mut summary = String::from("{\n");
    let _ = writeln!(
        summary,
        "  \"reference\": {{\"ds\": {}, \"phase_step\": {}, \"refinement\": {refinement}, \"max_convergence_db\": {conv_max:.4}, \"first_order_check_max_db\": {sanity_max:.4}, \"cases\": {{{}}}}},",
        resolution.ds, resolution.phase_step,
        cases.iter().zip(&reference_rel).zip(&convergence).map(|((c, r), cv)| format!(
            "\"{}\": {{\"rel_db\": {:?}, \"convergence_db\": {cv:.4}}}", c.name, r.map(|v| (v * 100.0).round() / 100.0)
        )).collect::<Vec<_>>().join(", ")
    );
    if skip_trace {
        summary.push_str("  \"traced\": null\n}");
        std::fs::write(output.join("double-diffraction-summary.json"), summary)?;
        println!("reference time {reference_time:.1}s");
        return Ok(());
    }

    let gpu = VkBackend::new()?;
    let mut csv = std::io::BufWriter::new(std::fs::File::create(output.join("double-diffraction-results.csv"))?);
    writeln!(csv, "radius,case,seed,band_hz,reference_rel_db,traced_rel_db,error_db")?;
    let mut radius_json = Vec::new();
    for &radius in &radii {
        println!("\nradius {radius}: error = traced - reference (dB), bands 62.5 Hz .. 8 kHz");
        let mut errors_all = Vec::new();
        let mut spreads = Vec::new();
        let mut build_ms = Vec::new();
        let mut peak_ratio: f64 = 0.0;
        // traced_rel[seed][case]
        let mut traced_rel: Vec<Vec<[f64; 8]>> = Vec::new();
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
            let mut per_case = Vec::new();
            for (ci, c) in cases.iter().enumerate() {
                let mut manager = SceneManager::new();
                manager.load(c.scene(radius)).expect("valid screen scene");
                let query = AcousticQuery {
                    query_id: 0,
                    source: PointSource::new(vec3(c.source[0] as f32, c.source[1] as f32, c.source[2] as f32)),
                    listener: ListenerPose::new(
                        vec3(c.receiver[0] as f32, c.receiver[1] as f32, c.receiver[2] as f32),
                        Vec3::X,
                        Vec3::Y,
                    ),
                };
                let t = Instant::now();
                let ir = pipeline.build_ir(&gpu, &mut manager, query)?;
                build_ms.push(t.elapsed().as_secs_f64() * 1000.0);
                let samples: Vec<f32> = ir.samples.iter().map(|s| s.left).collect();
                if samples.iter().any(|v| !v.is_finite()) {
                    return Err("non-finite traced IR".into());
                }
                let direct = 1.0 / dist(c.source, c.receiver);
                let peak = samples.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
                peak_ratio = peak_ratio.max(f64::from(peak) / direct);
                let gain = 20.0 * dist(c.source, c.receiver).log10();
                let rel = traced_levels(&samples, &frequencies).map(|v| v + gain);
                let err: [f64; 8] = std::array::from_fn(|b| rel[b] - reference_rel[ci][b]);
                println!("  seed {} {:>15}: traced {:6.1?} error {:6.1?}", 7 + seed, c.name, rel, err);
                for b in 0..8 {
                    writeln!(
                        csv,
                        "{radius},{},{},{},{:.3},{:.3},{:.3}",
                        c.name, 7 + seed, BANDS[b], reference_rel[ci][b], rel[b], err[b]
                    )?;
                    errors_all.push(err[b].abs());
                }
                per_case.push(rel);
            }
            traced_rel.push(per_case);
        }
        for ci in 0..cases.len() {
            for b in 0..8 {
                let v: Vec<f64> = traced_rel.iter().map(|s| s[ci][b]).collect();
                let max = v.iter().cloned().fold(f64::MIN, f64::max);
                let min = v.iter().cloned().fold(f64::MAX, f64::min);
                spreads.push(max - min);
            }
        }
        let mean = errors_all.iter().sum::<f64>() / errors_all.len() as f64;
        let max = percentile(&mut errors_all, 1.0);
        let spread_median = percentile(&mut spreads.clone(), 0.5);
        let spread_max = percentile(&mut spreads, 1.0);
        let median_ms = percentile(&mut build_ms, 0.5);
        println!("radius {radius}: mean |error| {mean:.2} dB, max {max:.2} dB, seed spread median {spread_median:.2} / max {spread_max:.2} dB, peak/direct {peak_ratio:.3}, median build {median_ms:.1} ms");
        radius_json.push(format!(
            "    \"{radius}\": {{\"mean_abs_db\": {mean:.3}, \"max_abs_db\": {max:.3}, \"seed_spread_db\": {{\"median\": {spread_median:.3}, \"max\": {spread_max:.3}}}, \"peak_over_direct\": {peak_ratio:.4}, \"median_build_ms\": {median_ms:.2}}}"
        ));
    }
    let _ = writeln!(
        summary,
        "  \"rays\": {rays}, \"bounces\": {bounces}, \"seeds\": {seeds},\n  \"traced\": {{\n{}\n  }}\n}}",
        radius_json.join(",\n")
    );
    csv.flush()?;
    std::fs::write(output.join("double-diffraction-summary.json"), summary)?;
    println!("total time {:.1}s (reference {reference_time:.1}s)", started.elapsed().as_secs_f64());
    Ok(())
}
