//! Measured rooms of the BRAS database (Aspöck et al., CC BY-SA 4.0), read
//! from a prepared directory outside the repository.
//!
//! `sound-engine/scripts/prepare_bras_extended.py` writes the directory: a
//! scene and position table per setup, the measured responses, the
//! loudspeaker's calibrated on-axis response and `setups.csv`; the scenes
//! are completed by [`crate::scenes::bras::read_setup`]. Each setup
//! traces every measured pair at the measurement rate, passes the response
//! through the loudspeaker, and compares third-octave levels with the
//! measurement over an early window that keeps later chamber reflections
//! out. Measurements have no exact answer, so every value is reported, not
//! checked.

use super::Case;
use crate::case::{CaseScene, Context, Measurement, Settings, Trace};
use crate::scenes::PositionPair;
use crate::scenes::bras::read_setup;
use sound_engine::core::config::AirConditions;
use std::cell::OnceCell;
use std::f64::consts::PI;
use std::io;
use std::path::Path;

/// Sample rate of every BRAS measurement.
const SAMPLE_RATE: u32 = 44_100;
/// Third-octave centres compared, in hertz.
const THIRD_OCTAVES: [f64; 12] = [
    125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0,
];
/// FFT length of the level analysis, longer than every window.
const ANALYSIS_LENGTH: usize = 32_768;

/// One case per setup listed in `directory/setups.csv`.
pub fn cases(directory: &Path) -> io::Result<Vec<Case>> {
    let invalid = |message: String| io::Error::new(io::ErrorKind::InvalidData, message);
    let table = std::fs::read_to_string(directory.join("setups.csv"))?;
    let source = read_f32(&directory.join("source.f32"))?;
    let mut cases = Vec::new();
    for line in table.lines().skip(1).filter(|line| !line.trim().is_empty()) {
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        let [name, bounces, window, advance] = fields[..] else {
            return Err(invalid(format!("setups.csv: malformed row {line}")));
        };
        let number = |text: &str| {
            text.parse::<f64>()
                .map_err(|_| invalid(format!("setups.csv: bad number in {line}")))
        };
        let (bounces, window, advance) = (
            number(bounces)? as u32,
            number(window)?,
            number(advance)? as usize,
        );
        let window = (window * f64::from(SAMPLE_RATE)).round() as usize;
        let (scene, positions) = read_setup(directory, name)?;
        let mut pairs = Vec::new();
        for pair in positions {
            let path = directory
                .join("measured")
                .join(format!("{}.f32", pair.name));
            if path.exists() {
                pairs.push((pair, read_f32(&path)?));
            }
        }
        if pairs.is_empty() {
            continue;
        }
        // The trace only needs to cover the window and the source advance.
        let seconds = (window + advance + 1) as f64 / f64::from(SAMPLE_RATE);
        let mut trace = Trace::new(scene, bounces, seconds);
        trace.air = Some(AirConditions::STANDARD);
        cases.push(setup_case(
            name.to_owned(),
            trace,
            pairs,
            source.clone(),
            window,
            advance,
        ));
    }
    Ok(cases)
}

fn setup_case(
    name: String,
    trace: Trace,
    pairs: Vec<(PositionPair, Vec<f32>)>,
    source: Vec<f32>,
    window: usize,
    advance: usize,
) -> Case {
    let measured_levels = OnceCell::new();
    Case {
        name,
        group: "measured",
        seeded: true,
        scene: Some(CaseScene::new(
            &trace,
            pairs
                .iter()
                .map(|(pair, _)| (pair.source, pair.listener))
                .collect(),
        )),
        run: Box::new(move |context| {
            let measured: &Vec<[f64; 12]> = measured_levels.get_or_init(|| {
                pairs
                    .iter()
                    .map(|(_, ir)| {
                        levels(
                            &ir.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
                            window,
                        )
                    })
                    .collect()
            });
            let settings = Settings {
                sample_rate: SAMPLE_RATE,
                ..context.settings.clone()
            };
            let context = Context::new(context.gpu, &settings, context.seed);
            let poses: Vec<_> = pairs
                .iter()
                .map(|(pair, _)| (pair.source, pair.listener))
                .collect();
            let traced = context.trace_all(&trace, &poses)?;
            let mut errors = Vec::new();
            for (ir, measured) in traced.iter().zip(measured) {
                let predicted = levels(&through_source(ir, &source, advance, window), window);
                errors.push(std::array::from_fn::<f64, 12, _>(|band| {
                    predicted[band] - measured[band]
                }));
            }
            let mut rmse: Vec<f64> = errors
                .iter()
                .map(|error| (error.iter().map(|e| e * e).sum::<f64>() / 12.0).sqrt())
                .collect();
            let mut measurements: Vec<Measurement> = THIRD_OCTAVES
                .iter()
                .enumerate()
                .map(|(band, center)| {
                    let mean =
                        errors.iter().map(|error| error[band]).sum::<f64>() / errors.len() as f64;
                    Measurement::report(format!("mean level error {center} Hz"), "dB", mean)
                })
                .collect();
            measurements.push(Measurement::report(
                "median pair rms error",
                "dB",
                crate::analysis::percentile(&mut rmse, 0.5),
            ));
            measurements.push(Measurement::report(
                "max pair rms error",
                "dB",
                crate::analysis::percentile(&mut rmse, 1.0),
            ));
            measurements.push(Measurement::report("pairs", "", errors.len() as f64));
            Ok(measurements)
        }),
    }
}

/// The traced response as the loudspeaker plays it: convolved with its
/// on-axis response and moved `advance` samples earlier, the fixed time
/// origin of that response. Only the first `length` samples are kept.
fn through_source(ir: &[f32], source: &[f32], advance: usize, length: usize) -> Vec<f64> {
    (advance..advance + length)
        .map(|n| {
            let first = n.saturating_sub(source.len() - 1);
            (first..=n.min(ir.len() - 1))
                .map(|k| f64::from(ir[k]) * f64::from(source[n - k]))
                .sum()
        })
        .collect()
}

/// Third-octave levels in dB of the first `window` samples: a 3 ms
/// cosine-squared fade-out, then the mean power of the FFT bins in each band.
fn levels(wave: &[f64], window: usize) -> [f64; 12] {
    let mut wave = wave[..window.min(wave.len())].to_vec();
    let fade = (0.003 * f64::from(SAMPLE_RATE)).round() as usize;
    let start = wave.len().saturating_sub(fade);
    for (i, value) in wave[start..].iter_mut().enumerate() {
        let angle = PI / 2.0 * i as f64 / (fade - 1) as f64;
        *value *= angle.cos().powi(2);
    }
    let resolution = f64::from(SAMPLE_RATE) / ANALYSIS_LENGTH as f64;
    THIRD_OCTAVES.map(|center| {
        let (low, high) = (
            center / 2_f64.powf(1.0 / 6.0),
            center * 2_f64.powf(1.0 / 6.0),
        );
        let bins = (low / resolution).ceil() as usize..(high / resolution).ceil() as usize;
        let count = bins.len() as f64;
        let power: f64 = bins.map(|bin| bin_power(&wave, bin)).sum();
        10.0 * (power / count).max(1.0e-30).log10()
    })
}

/// `|X[bin]|^2` of the zero-padded `ANALYSIS_LENGTH`-point DFT, by the
/// Goertzel recurrence.
fn bin_power(wave: &[f64], bin: usize) -> f64 {
    let coefficient = 2.0 * (2.0 * PI * bin as f64 / ANALYSIS_LENGTH as f64).cos();
    let (mut s1, mut s2) = (0.0, 0.0);
    for &x in wave {
        let s = x + coefficient * s1 - s2;
        s2 = s1;
        s1 = s;
    }
    s1 * s1 + s2 * s2 - coefficient * s1 * s2
}

fn read_f32(path: &Path) -> io::Result<Vec<f32>> {
    let bytes = std::fs::read(path)
        .map_err(|error| io::Error::new(error.kind(), format!("{}: {error}", path.display())))?;
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

#[cfg(test)]
#[path = "../../tests/unit/cases/measured.rs"]
mod tests;
