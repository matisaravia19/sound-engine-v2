//! Running cases over settings and seeds, and writing the results.

use crate::case::{Case, Context, Measurement, Settings};
use sound_engine::gpu::backend::VkBackend;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{self, Write as _};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

/// One measurement of one case run.
#[derive(Debug, Clone)]
pub struct Row {
    /// Index of the settings in the sweep.
    pub settings: usize,
    /// Case name.
    pub case: String,
    /// Case group.
    pub group: &'static str,
    /// Seed of the run; `None` for unseeded cases.
    pub seed: Option<u32>,
    /// The measurement.
    pub measurement: Measurement,
}

/// Runs every case under every settings and seed, in that nesting order,
/// calling `report` after each case run. A case that fails to run yields
/// one failed `error` row and the sweep goes on.
pub fn run(
    gpu: &Arc<VkBackend>,
    cases: &[Case],
    sweep: &[Settings],
    seeds: &[u32],
    mut report: impl FnMut(&[Row]),
) -> Vec<Row> {
    let mut rows = Vec::new();
    for (index, settings) in sweep.iter().enumerate() {
        for &seed in seeds {
            let context = Context::new(gpu, settings, seed);
            for case in cases.iter().filter(|case| case.seeded || seed == seeds[0]) {
                let mut measurements = (case.run)(&context).unwrap_or_else(|error| {
                    vec![Measurement {
                        quantity: format!("error: {error}"),
                        unit: "",
                        value: f64::NAN,
                        expected: None,
                        tolerance: Some(0.0),
                    }]
                });
                let (time, traces) = context.trace_time();
                if traces > 0 && case.group != "perf" {
                    measurements.push(Measurement::report(
                        "mean trace time",
                        "ms",
                        time.as_secs_f64() * 1_000.0,
                    ));
                }
                let start = rows.len();
                rows.extend(measurements.into_iter().map(|measurement| Row {
                    settings: index,
                    case: case.name.clone(),
                    group: case.group,
                    seed: case.seeded.then_some(seed),
                    measurement,
                }));
                report(&rows[start..]);
            }
        }
    }
    rows
}

/// Rows whose check failed.
pub fn failures(rows: &[Row]) -> Vec<&Row> {
    rows.iter()
        .filter(|row| row.measurement.passed() == Some(false))
        .collect()
}

/// One line per row, for test output and failure lists.
pub fn describe(row: &Row) -> String {
    let m = &row.measurement;
    let seed = row
        .seed
        .map_or(String::new(), |seed| format!(" seed {seed}"));
    let mut line = format!(
        "{}{seed}: {} = {:.4} {}",
        row.case, m.quantity, m.value, m.unit
    );
    if let Some(expected) = m.expected {
        let _ = write!(line, ", exact {expected:.4}");
    }
    if let Some(tolerance) = m.tolerance {
        let bound = if m.expected.is_some() {
            "tolerance"
        } else {
            "limit"
        };
        let _ = write!(line, ", {bound} {tolerance}");
    }
    line
}

/// A table with one line per settings and case: checks passed and the
/// largest error relative to its tolerance.
pub fn summary(rows: &[Row], sweep: &[Settings]) -> String {
    let mut cases: BTreeMap<(usize, &str, &str), (usize, usize, f64)> = BTreeMap::new();
    for row in rows {
        let entry = cases
            .entry((row.settings, row.group, &row.case))
            .or_default();
        if let Some(passed) = row.measurement.passed() {
            entry.0 += usize::from(passed);
            entry.1 += 1;
            let m = &row.measurement;
            let size =
                m.error().map_or(m.value, f64::abs) / m.tolerance.unwrap().max(f64::MIN_POSITIVE);
            entry.2 = entry.2.max(if size.is_nan() {
                f64::INFINITY
            } else {
                size
            });
        }
    }
    let mut text = String::new();
    let mut current = None;
    for ((settings, group, case), (passed, checked, worst)) in cases {
        if current != Some(settings) {
            current = Some(settings);
            let _ = writeln!(text, "\n{}", label(&sweep[settings]));
            let _ = writeln!(
                text,
                "  {:<20} {:<36} {:>9} {:>11}",
                "group", "case", "passed", "worst/tol"
            );
        }
        let status = if checked == 0 {
            "report".to_owned()
        } else {
            format!("{passed}/{checked}")
        };
        let worst = if checked == 0 {
            String::new()
        } else {
            format!("{worst:.2}")
        };
        let flag = if passed < checked {
            "  FAIL"
        } else {
            ""
        };
        let _ = writeln!(
            text,
            "  {group:<20} {case:<36} {status:>9} {worst:>11}{flag}"
        );
    }
    text
}

/// Short description of settings, such as `rays=1048576 bands=8 rate=48000`.
pub fn label(settings: &Settings) -> String {
    let mut text = format!(
        "rays={} bands={} rate={}",
        settings.rays, settings.bands, settings.sample_rate
    );
    if let Some(radius) = settings.radius {
        let _ = write!(text, " radius={radius}");
    }
    if let Some(bounces) = settings.bounces {
        let _ = write!(text, " bounces={bounces}");
    }
    text
}

/// Writes every row as CSV.
pub fn write_csv(path: &Path, rows: &[Row], sweep: &[Settings]) -> io::Result<()> {
    let mut file = io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(
        file,
        "rays,bands,sample_rate,radius,bounces,group,case,seed,quantity,unit,value,expected,error,tolerance,passed"
    )?;
    let optional = |value: Option<f64>| value.map_or(String::new(), |v| v.to_string());
    for row in rows {
        let s = &sweep[row.settings];
        let m = &row.measurement;
        writeln!(
            file,
            "{},{},{},{},{},{},{},{},\"{}\",{},{},{},{},{},{}",
            s.rays,
            s.bands,
            s.sample_rate,
            optional(s.radius.map(f64::from)),
            optional(s.bounces.map(f64::from)),
            row.group,
            row.case,
            row.seed.map_or(String::new(), |seed| seed.to_string()),
            m.quantity.replace('"', "'"),
            m.unit,
            m.value,
            optional(m.expected),
            optional(m.error()),
            optional(m.tolerance),
            m.passed()
                .map_or(String::new(), |passed| passed.to_string()),
        )?;
    }
    file.flush()
}

/// The checked-out revision, with `+dirty` for uncommitted tracked edits, or
/// `unknown` outside a Git checkout.
pub fn revision() -> String {
    let git = |args: &[&str]| {
        Command::new("git")
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .args(args)
            .output()
            .ok()
            .filter(|output| output.status.success())
            .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
    };
    let Some(mut revision) = git(&["rev-parse", "HEAD"]) else {
        return "unknown".into();
    };
    if git(&["status", "--porcelain", "--untracked-files=no"])
        .is_some_and(|status| !status.is_empty())
    {
        revision.push_str("+dirty");
    }
    revision
}
