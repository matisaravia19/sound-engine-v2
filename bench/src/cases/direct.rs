//! Direct sound: spherical spreading, delay, occlusion and air absorption.

use super::LevelsCase;
use crate::analysis::Bands;
use crate::case::{Case, CaseScene, Context, Measurement, Settings, Trace};
use crate::reference::{Arrival, Complex, SPEED_OF_SOUND};
use crate::scenes::geometry::{empty_scene, quad_x, scene_from_walls};
use glam::{Vec3, vec3};
use sound_engine::core::config::AirConditions;
use std::f64::consts::PI;

/// A direct path deposits one exact sample: only rounding remains.
const TOLERANCE_DB: f64 = 0.01;

pub(super) fn cases() -> Vec<Case> {
    // An oblique direction, so no axis lines up with the ray lattice.
    let direction = vec3(1.003, 0.217, -0.091).normalize();
    let mut cases: Vec<Case> = [1.0, 2.0, 5.0]
        .map(|distance| free_field(format!("free-field-{distance}m"), direction * distance))
        .into_iter()
        .collect();
    cases.push(few_rays());
    cases.push(occlusion());
    cases.push(air_absorption());
    cases
}

fn free_field(name: String, listener: Vec3) -> Case {
    let distance = f64::from(listener.length());
    LevelsCase {
        name,
        group: "direct",
        trace: Trace::new(empty_scene(), 0, 0.05),
        source: Vec3::ZERO,
        listener,
        exact: Box::new(move |bands| bands.exact(&[Arrival::spherical(distance)])),
        tolerance_db: Some(TOLERANCE_DB),
        peak_delay: Some(distance / SPEED_OF_SOUND),
    }
    .into_case()
}

/// The direct path does not depend on the ray count: 64 rays give the same
/// response as the configured count.
fn few_rays() -> Case {
    let mut free_field = free_field("free-field-64-rays".into(), vec3(0.6, 0.0, 0.8));
    Case {
        scene: free_field.scene.take(),
        run: Box::new(move |context| {
            let settings = Settings {
                rays: 64,
                ..context.settings.clone()
            };
            (free_field.run)(&Context::new(context.gpu, &settings, context.seed))
        }),
        ..header("free-field-64-rays")
    }
}

/// A wall without diffraction edges removes the direct path completely.
fn occlusion() -> Case {
    let wall = scene_from_walls(vec![quad_x(0.0, -2.0, 2.0, -2.0, 2.0)], 0.0);
    let trace = Trace::new(wall, 1, 0.05);
    let (source, listener) = (vec3(-1.0, 0.0, 0.0), vec3(1.0, 0.0, 0.0));
    Case {
        scene: Some(CaseScene::new(&trace, vec![(source, listener)])),
        run: Box::new(move |context| {
            let ir = context.trace(&trace, source, listener)?;
            let energy = ir.iter().map(|v| f64::from(*v).powi(2)).sum();
            Ok(vec![Measurement::at_most("energy", "", energy, 0.0)])
        }),
        ..header("occluded")
    }
}

/// Twenty meters of standard air: the ISO 9613-1 attenuation varies inside
/// each band, while the tracer applies its value at the band centre.
fn air_absorption() -> Case {
    let distance = 20.0;
    let mut trace = Trace::new(empty_scene(), 0, 0.1);
    trace.air = Some(AirConditions::STANDARD);
    LevelsCase {
        name: "air-20m".into(),
        group: "direct",
        trace,
        source: Vec3::ZERO,
        listener: vec3(0.0, 0.0, -distance as f32),
        exact: Box::new(move |bands: &Bands| {
            bands.levels(|frequency, _| {
                let k = 2.0 * PI * frequency / SPEED_OF_SOUND;
                let decibels =
                    AirConditions::STANDARD.attenuation_db_per_meter(frequency) * distance;
                let gain = 10_f64.powf(-decibels / 20.0);
                Complex::from_polar(gain / distance, -k * distance)
            })
        }),
        tolerance_db: Some(0.5),
        peak_delay: None,
    }
    .into_case()
}

/// A case shell in the direct group, for cases that write their own body.
fn header(name: &str) -> Case {
    Case {
        name: name.into(),
        group: "direct",
        seeded: true,
        run: Box::new(|_| Ok(Vec::new())),
        scene: None,
    }
}
