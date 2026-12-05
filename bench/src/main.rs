//! Runs the benchmark cases over a sweep of engine settings.
//!
//! Every list option sweeps: `--rays 65536,1048576 --bands 1,8` runs each
//! case under all four combinations. Results go to `DIR/results.csv` and
//! `DIR/summary.txt`; the exit status is 1 when a check fails.

use bench::case::Settings;
use bench::run::{self, Row};
use sound_engine::gpu::backend::VkBackend;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const USAGE: &str = "\
Usage: bench [options]
  --list                 list the cases and exit
  --group G[,G...]       run only these groups
  --case TEXT[,TEXT...]  run only cases whose name contains one of these
  --rays N[,N...]        listener rays per trace (default 1048576)
  --bands N[,N...]       traced frequency bands, 1 to 8 (default 8)
  --rate HZ[,HZ...]      sample rate (default 48000)
  --radius M[,M...]      strip width of every diffraction edge (default: per case)
  --bounces N[,N...]     reflection order of every trace (default: per case)
  --seeds N              ray seeds per run, starting at 7 (default 2)
  --bras DIR             add the measured group from prepared BRAS fixtures
                         (see sound-engine/scripts/prepare_bras_extended.py)
  --output DIR           result directory (default output/bench/<time>)";

struct Options {
    list: bool,
    groups: Vec<String>,
    cases: Vec<String>,
    sweep: Vec<Settings>,
    seeds: Vec<u32>,
    bras: Option<PathBuf>,
    output: PathBuf,
}

fn parse() -> Result<Options, String> {
    let mut args = std::env::args().skip(1);
    let defaults = Settings::default();
    let mut rays = vec![defaults.rays];
    let mut bands = vec![defaults.bands];
    let mut rates = vec![defaults.sample_rate];
    let mut radii = vec![None];
    let mut bounces = vec![None];
    let mut options = Options {
        list: false,
        groups: Vec::new(),
        cases: Vec::new(),
        sweep: Vec::new(),
        seeds: vec![7, 8],
        bras: None,
        output: PathBuf::new(),
    };
    let mut output = None;
    while let Some(flag) = args.next() {
        if flag == "--list" {
            options.list = true;
            continue;
        }
        if flag == "--help" || flag == "-h" {
            return Err(USAGE.into());
        }
        let value = args.next().ok_or(format!("{flag} needs a value"))?;
        let words = || value.split(',').map(str::to_owned).collect::<Vec<_>>();
        match flag.as_str() {
            "--group" => options.groups = words(),
            "--case" => options.cases = words(),
            "--rays" => rays = list(&value)?,
            "--bands" => bands = list(&value)?,
            "--rate" => rates = list(&value)?,
            "--radius" => radii = list(&value)?.into_iter().map(Some).collect(),
            "--bounces" => bounces = list(&value)?.into_iter().map(Some).collect(),
            "--seeds" => {
                let count: u32 = value.parse().map_err(|_| "--seeds needs a count")?;
                options.seeds = (7..7 + count.max(1)).collect();
            }
            "--bras" => options.bras = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown option {flag}\n\n{USAGE}")),
        }
    }
    for &rays in &rays {
        for &bands in &bands {
            for &sample_rate in &rates {
                for &radius in &radii {
                    for &bounces in &bounces {
                        options.sweep.push(Settings {
                            rays,
                            bands,
                            sample_rate,
                            radius,
                            bounces,
                        });
                    }
                }
            }
        }
    }
    options.output = output.unwrap_or_else(|| {
        let time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |t| t.as_secs());
        PathBuf::from(format!("output/bench/{time}"))
    });
    Ok(options)
}

fn list<T: std::str::FromStr>(value: &str) -> Result<Vec<T>, String> {
    value
        .split(',')
        .map(|item| {
            item.trim()
                .parse()
                .map_err(|_| format!("invalid value {item}"))
        })
        .collect()
}

fn main() -> ExitCode {
    let options = match parse() {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(2);
        }
    };
    let mut cases = bench::cases::all();
    if let Some(directory) = &options.bras {
        match bench::cases::measured::cases(directory) {
            Ok(measured) => cases.extend(measured),
            Err(error) => {
                eprintln!(
                    "cannot read the BRAS fixtures in {}: {error}",
                    directory.display()
                );
                return ExitCode::from(2);
            }
        }
    }
    let cases: Vec<_> = cases
        .into_iter()
        .filter(|case| options.groups.is_empty() || options.groups.iter().any(|g| g == case.group))
        .filter(|case| {
            options.cases.is_empty() || options.cases.iter().any(|c| case.name.contains(c.as_str()))
        })
        .collect();
    if options.list {
        for case in &cases {
            println!("{:<20} {}", case.group, case.name);
        }
        return ExitCode::SUCCESS;
    }
    if cases.is_empty() {
        eprintln!("no case matches the selection");
        return ExitCode::from(2);
    }
    let gpu = match VkBackend::new() {
        Ok(gpu) => Arc::new(gpu),
        Err(error) => {
            eprintln!("cannot start the GPU backend: {error}");
            return ExitCode::FAILURE;
        }
    };

    let started = Instant::now();
    let rows = run::run(
        &gpu,
        &cases,
        &options.sweep,
        &options.seeds,
        |rows: &[Row]| {
            let Some(first) = rows.first() else { return };
            let failed = run::failures(rows);
            let seed = first
                .seed
                .map_or(String::new(), |seed| format!(" seed {seed}"));
            let status = if failed.is_empty() {
                "ok"
            } else {
                "FAIL"
            };
            eprintln!(
                "{} {}{seed}: {status}",
                run::label(&options.sweep[first.settings]),
                first.case
            );
            for row in failed {
                eprintln!("    {}", run::describe(row));
            }
        },
    );

    let summary = format!(
        "revision {}\ncommand {}\nseeds {:?}\nelapsed {:.1} s\n{}",
        run::revision(),
        std::env::args().collect::<Vec<_>>().join(" "),
        options.seeds,
        started.elapsed().as_secs_f64(),
        run::summary(&rows, &options.sweep),
    );
    println!("{summary}");
    let written = std::fs::create_dir_all(&options.output)
        .and_then(|()| run::write_csv(&options.output.join("results.csv"), &rows, &options.sweep))
        .and_then(|()| std::fs::write(options.output.join("summary.txt"), &summary));
    match written {
        Ok(()) => println!("results in {}", options.output.display()),
        Err(error) => eprintln!(
            "cannot write results to {}: {error}",
            options.output.display()
        ),
    }
    if run::failures(&rows).is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
