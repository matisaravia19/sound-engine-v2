//! First-order diffraction by rigid wedges, against the exact wedge field.
//!
//! Receivers sit in the reflection, lit and shadow zones of a thin screen, a
//! right-angle corner and a 210 degree wedge, and walk across the shadow and
//! reflection boundaries, where the exact field is continuous and a model
//! that switches paths on and off is not.

use super::{LevelsCase, level_errors};
use crate::analysis::{Bands, Levels};
use crate::case::{Case, CaseScene, Measurement, Trace};
use crate::reference::wedge::Wedge;
use glam::{Vec3, vec3};
use sound_engine::scene::{BAND_CENTERS_HZ, BAND_COUNT};
use std::cell::OnceCell;
use std::f64::consts::PI;

/// Edge half length in meters; the edge ends lie far outside every path.
const HALF_LENGTH: f64 = 30.0;
/// Strip width of the edges unless the settings override it.
const RADIUS: f32 = 1.25;
/// Reflection order: an edge event plus a face reflection.
const BOUNCES: u32 = 2;
/// Response length in seconds.
const SECONDS: f64 = 0.25;
/// Allowed level error per zone, in dB: the current edge model's accuracy
/// with some margin, worst at 8 kHz. Tighten them as the model improves.
const REFLECTION_ZONE_DB: f64 = 0.5;
const LIT_ZONE_DB: f64 = 2.0;
const SHADOW_ZONE_DB: f64 = 2.5;
/// Allowed level error along a boundary walk, and allowed excess of a step
/// between neighbouring receivers over the exact step, in dB.
const WALK_DB: f64 = 3.0;
const WALK_STEP_DB: f64 = 3.0;
/// Allowed level change when source and listener swap, in dB.
const RECIPROCITY_DB: f64 = 3.0;

pub(super) fn cases() -> Vec<Case> {
    let wedge = |exterior| Wedge {
        exterior,
        half_length: HALF_LENGTH,
    };
    let (screen, corner, wedge210) = (
        wedge(2.0 * PI),
        wedge(1.5 * PI),
        wedge(210_f64.to_radians()),
    );
    // Name, wedge, source angle over pi, and receivers as (angle over pi, zone).
    type Plan<'a> = (&'a str, Wedge, f64, &'a [(f64, &'a str)]);
    let plans: [Plan; 3] = [
        (
            "screen",
            screen,
            0.35,
            &[
                (0.3, "reflection"),
                (0.9, "lit"),
                (1.45, "shadow"),
                (1.7, "shadow"),
            ],
        ),
        (
            "corner270",
            corner,
            0.25,
            &[
                (0.4, "reflection"),
                (0.9, "lit"),
                (1.35, "shadow"),
                (1.45, "shadow"),
            ],
        ),
        (
            "wedge210",
            wedge210,
            0.1,
            &[(0.5, "reflection"), (0.95, "lit"), (1.14, "shadow")],
        ),
    ];
    let mut cases = Vec::new();
    for (name, wedge, source_angle, receivers) in plans {
        let source_angle = source_angle * PI;
        let source = wedge.point(source_angle, 2.5, 0.0);
        let receiver = |angle: f64| wedge.point(angle, 3.5, 0.6);
        for &(angle, zone) in receivers {
            let tolerance = match zone {
                "reflection" => REFLECTION_ZONE_DB,
                "lit" => LIT_ZONE_DB,
                _ => SHADOW_ZONE_DB,
            };
            cases.push(position(
                format!("{name}-{zone}-{angle:.2}pi"),
                wedge,
                source,
                receiver(angle * PI),
                tolerance,
            ));
        }
        // Walks of ten steps over +-0.34 rad; no step lands on the boundary,
        // where the exact field jumps.
        if name != "wedge210" {
            for (boundary, label) in [
                (source_angle + PI, "shadow"),
                (PI - source_angle, "reflection"),
            ] {
                let receivers = (0..10)
                    .map(|step| receiver(boundary + (step as f64 - 4.5) * 0.075))
                    .collect();
                cases.push(walk(
                    format!("{name}-{label}-walk"),
                    wedge,
                    source,
                    receivers,
                ));
            }
        }
    }
    // Shadow receivers off the symmetric plane and along the edge.
    for (name, source, receiver) in [
        (
            "corner270-symmetric",
            vec3(-2.0, 0.0, 3.0),
            vec3(-2.0, 0.0, -3.0),
        ),
        (
            "corner270-axial",
            vec3(-2.0, 1.0, 3.0),
            vec3(-2.0, -1.0, -3.0),
        ),
    ] {
        cases.push(position(
            name.into(),
            corner,
            source,
            receiver,
            SHADOW_ZONE_DB,
        ));
    }
    cases.push(reciprocity(
        corner,
        vec3(-1.0, 0.0, 2.0),
        vec3(-3.0, 0.0, -4.0),
    ));
    cases
}

fn position(name: String, wedge: Wedge, source: Vec3, listener: Vec3, tolerance_db: f64) -> Case {
    LevelsCase {
        name,
        group: "diffraction",
        trace: Trace::new(wedge.scene(RADIUS), BOUNCES, SECONDS),
        source,
        listener,
        exact: Box::new(move |bands| bands.exact(&wedge.exact(source, listener))),
        tolerance_db: Some(tolerance_db),
        peak_delay: None,
    }
    .into_case()
}

/// Receivers across a boundary: the largest level error, and the largest
/// excess of a traced step between neighbours over the exact step.
fn walk(name: String, wedge: Wedge, source: Vec3, receivers: Vec<Vec3>) -> Case {
    let trace = Trace::new(wedge.scene(RADIUS), BOUNCES, SECONDS);
    let exact: OnceCell<Vec<Levels>> = OnceCell::new();
    Case {
        name,
        group: "diffraction",
        seeded: true,
        scene: Some(CaseScene::new(
            &trace,
            receivers.iter().map(|&r| (source, r)).collect(),
        )),
        run: Box::new(move |context| {
            let bands = Bands::new();
            let exact = exact.get_or_init(|| {
                receivers
                    .iter()
                    .map(|&r| bands.exact(&wedge.exact(source, r)))
                    .collect()
            });
            let poses: Vec<_> = receivers.iter().map(|&r| (source, r)).collect();
            let traced: Vec<Levels> = context
                .trace_all(&trace, &poses)?
                .iter()
                .map(|ir| bands.traced(ir, context.settings.sample_rate))
                .collect();
            let mut measurements = Vec::new();
            for band in 0..BAND_COUNT {
                let center = BAND_CENTERS_HZ[band];
                let error = traced
                    .iter()
                    .zip(exact)
                    .map(|(t, e)| (t[band] - e[band]).abs())
                    .fold(0.0, f64::max);
                let step = traced
                    .windows(2)
                    .zip(exact.windows(2))
                    .map(|(t, e)| ((t[1][band] - t[0][band]) - (e[1][band] - e[0][band])).abs())
                    .fold(0.0, f64::max);
                measurements.push(Measurement::at_most(
                    format!("max level error {center} Hz"),
                    "dB",
                    error,
                    WALK_DB,
                ));
                measurements.push(Measurement::at_most(
                    format!("max step excess {center} Hz"),
                    "dB",
                    step,
                    WALK_STEP_DB,
                ));
            }
            Ok(measurements)
        }),
    }
}

/// Swapping source and listener must not change the response.
fn reciprocity(wedge: Wedge, a: Vec3, b: Vec3) -> Case {
    let trace = Trace::new(wedge.scene(RADIUS), BOUNCES, SECONDS);
    let exact = OnceCell::new();
    Case {
        name: "corner270-reciprocity".into(),
        group: "diffraction",
        seeded: true,
        scene: Some(CaseScene::new(&trace, vec![(a, b), (b, a)])),
        run: Box::new(move |context| {
            let bands = Bands::new();
            let exact = exact.get_or_init(|| bands.exact(&wedge.exact(a, b)));
            let sample_rate = context.settings.sample_rate;
            let irs = context.trace_all(&trace, &[(a, b), (b, a)])?;
            let forward = bands.traced(&irs[0], sample_rate);
            let reversed = bands.traced(&irs[1], sample_rate);
            let mut measurements = level_errors(&forward, exact, Some(SHADOW_ZONE_DB));
            for band in 0..BAND_COUNT {
                measurements.push(Measurement::near(
                    format!("reversal change {} Hz", BAND_CENTERS_HZ[band]),
                    "dB",
                    reversed[band] - forward[band],
                    0.0,
                    Some(RECIPROCITY_DB),
                ));
            }
            Ok(measurements)
        }),
    }
}
