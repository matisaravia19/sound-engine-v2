//! The benchmark cases, by group.
//!
//! Acoustic cases trace one scene and compare octave-band levels, or single
//! arrivals, with an exact response; signal cases run the convolver on
//! inputs whose output is known exactly; perf cases time the real-time
//! paths. Every case holds its own tolerances: they state how close the
//! engine must be at the default settings.

mod arrivals;
mod convolution;
mod diffraction;
mod diffuse;
mod direct;
mod double_diffraction;
pub mod measured;
mod perf;
mod reflection;

use crate::analysis::{Bands, Levels};
use crate::case::{Case, CaseScene, Context, Measurement, Trace};
use glam::Vec3;
use sound_engine::scene::BAND_CENTERS_HZ;
use std::cell::OnceCell;

/// Every case, in group order.
pub fn all() -> Vec<Case> {
    let mut cases = Vec::new();
    cases.extend(direct::cases());
    cases.extend(arrivals::cases());
    cases.extend(diffuse::cases());
    cases.extend(reflection::cases());
    cases.extend(diffraction::cases());
    cases.extend(double_diffraction::cases());
    cases.extend(convolution::cases());
    cases.extend(perf::cases());
    cases
}

/// An acoustic case at one source/listener pair.
pub(crate) struct LevelsCase {
    pub name: String,
    pub group: &'static str,
    pub trace: Trace,
    pub source: Vec3,
    pub listener: Vec3,
    /// Exact octave-band levels; computed once, on first use.
    pub exact: Box<dyn Fn(&Bands) -> Levels>,
    /// Allowed level error in dB per band; `None` only reports.
    pub tolerance_db: Option<f64>,
    /// Delay in seconds of the strongest exact arrival, to check that the
    /// traced IR peaks at the nearest sample.
    pub peak_delay: Option<f64>,
}

impl LevelsCase {
    pub fn into_case(self) -> Case {
        let exact = OnceCell::new();
        Case {
            name: self.name.clone(),
            group: self.group,
            seeded: true,
            scene: Some(CaseScene::new(
                &self.trace,
                vec![(self.source, self.listener)],
            )),
            run: Box::new(move |context: &Context| {
                let bands = Bands::new();
                let exact = exact.get_or_init(|| (self.exact)(&bands));
                let ir = context.trace(&self.trace, self.source, self.listener)?;
                let sample_rate = context.settings.sample_rate;
                let mut measurements =
                    level_errors(&bands.traced(&ir, sample_rate), exact, self.tolerance_db);
                if let Some(delay) = self.peak_delay {
                    let peak = ir
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                        .map_or(0, |(index, _)| index);
                    // Arrivals land on the nearest sample, half a sample away at most.
                    measurements.push(Measurement::near(
                        "peak delay",
                        "samples",
                        peak as f64,
                        delay * f64::from(sample_rate),
                        Some(0.5 + 1.0e-6),
                    ));
                }
                Ok(measurements)
            }),
        }
    }
}

/// One measurement per band of traced against exact levels.
pub(crate) fn level_errors(
    traced: &Levels,
    exact: &Levels,
    tolerance_db: Option<f64>,
) -> Vec<Measurement> {
    traced
        .iter()
        .zip(exact)
        .zip(BAND_CENTERS_HZ)
        .map(|((&traced, &exact), center)| {
            Measurement::near(
                format!("level {center} Hz"),
                "dB",
                traced,
                exact,
                tolerance_db,
            )
        })
        .collect()
}

#[cfg(test)]
#[path = "../../tests/unit/cases/mod.rs"]
mod tests;
