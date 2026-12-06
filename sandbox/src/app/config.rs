//! Default audio and acoustic budgets for interactive playback.
use sound_engine::core::config::{
    AcousticsConfig, AirConditions, AuralizationConfig, EngineConfig, IrCacheConfig,
    OutputChannels, SoundConfig,
};

use sound_engine::core::error::{SoundError, SoundResult};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

const BLOCK_SIZE: usize = 1024;
const IR_SECONDS: u32 = 2;

/// Builds the sandbox audio and ray budgets at the output device sample rate.
fn engine_config(sample_rate: u32) -> EngineConfig {
    EngineConfig {
        sound: SoundConfig {
            output_channels: OutputChannels::Stereo,
            sample_rate,
            ir_num_samples: sample_rate * IR_SECONDS,
        },
        acoustics: AcousticsConfig {
            listener_ray_count: 1_000_000,
            max_bounces: 3,
            minimum_throughput: 1.0e-6,
            sampling_seed: 0,
            air: Some(AirConditions::STANDARD),
            band_count: 8,
        },
        cache: IrCacheConfig::default(),
        head_model: Default::default(),
        auralization: AuralizationConfig {
            block_size: BLOCK_SIZE,
        },
    }
}

/// Validated startup settings for the playground.
pub(super) struct Options {
    /// Shows usage without creating device resources.
    pub help: bool,
    /// Prints the available scene identifiers.
    pub list_scenes: bool,
    /// Root of the optional prepared BRAS fixtures.
    pub benchmark_root: PathBuf,
    /// Catalog identifier selected at startup.
    pub scene: Option<String>,
    /// WAV new sources play; the other WAV files in its folder are offered too.
    pub sound: PathBuf,
    /// Width of the editable room's doorway diffraction strips, in meters.
    pub diffraction_radius: f32,
    /// Linear dry-sound gain, separate from acoustic pressure.
    pub volume: f32,
    /// Optional duration of automated camera movement.
    pub camera_stress: Option<Duration>,
    /// Optional destination for measured frame times.
    pub frame_report: Option<PathBuf>,
    rays: Option<u32>,
    bounces: Option<u32>,
}

impl Default for Options {
    fn default() -> Self {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        Self {
            help: false,
            list_scenes: false,
            benchmark_root: root.join("../output"),
            scene: None,
            sound: root.join("../../circus.wav"),
            diffraction_radius: 1.25,
            volume: 0.6,
            camera_stress: None,
            frame_report: None,
            rays: None,
            bounces: None,
        }
    }
}

impl Options {
    /// Parses named options and rejects invalid values before device allocation.
    pub(super) fn parse(arguments: impl IntoIterator<Item = String>) -> SoundResult<Self> {
        let mut options = Self::default();
        for argument in arguments {
            match argument.as_str() {
                "--help" | "-h" => options.help = true,
                "--list-scenes" => options.list_scenes = true,
                _ => {
                    let (name, value) = argument.split_once('=').ok_or_else(|| {
                        SoundError::invalid_argument(format!("unknown option: {argument}"))
                    })?;
                    if value.is_empty() {
                        return Err(SoundError::invalid_argument(format!("empty {name}")));
                    }
                    match name {
                        "--benchmark-root" => options.benchmark_root = value.into(),
                        "--scene" => options.scene = Some(value.into()),
                        "--sound" => options.sound = value.into(),
                        "--diffraction-radius" => options.diffraction_radius = parse(name, value)?,
                        "--volume" => options.volume = parse(name, value)?,
                        "--rays" => options.rays = Some(parse(name, value)?),
                        "--bounces" => options.bounces = Some(parse(name, value)?),
                        "--frame-report" => options.frame_report = Some(value.into()),
                        "--camera-stress-seconds" => {
                            let seconds: f32 = parse(name, value)?;
                            let duration = Duration::try_from_secs_f32(seconds).map_err(|_| {
                                SoundError::invalid_argument(format!("invalid {name}"))
                            })?;
                            if duration.is_zero() {
                                return Err(SoundError::invalid_argument(format!(
                                    "{name} must be positive"
                                )));
                            }
                            options.camera_stress = Some(duration);
                        }
                        _ => {
                            return Err(SoundError::invalid_argument(format!(
                                "unknown option: {name}"
                            )));
                        }
                    }
                }
            }
        }

        if !options.diffraction_radius.is_finite() || options.diffraction_radius <= 0.0 {
            return Err(SoundError::invalid_argument(
                "diffraction radius must be positive and finite",
            ));
        }
        if !options.volume.is_finite() || options.volume < 0.0 {
            return Err(SoundError::invalid_argument(
                "volume must be finite and non-negative",
            ));
        }
        if options.rays == Some(0) {
            return Err(SoundError::invalid_argument("ray count must be positive"));
        }
        Ok(options)
    }

    /// The sounds a source can play: every WAV file in the folder of
    /// `sound`, sorted by name, and the index of `sound` among them, which
    /// new sources start with.
    pub(super) fn sounds(&self) -> (Vec<PathBuf>, usize) {
        let is_wav = |path: &Path| {
            path.extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("wav"))
        };
        let mut sounds: Vec<PathBuf> = self
            .sound
            .parent()
            .and_then(|folder| std::fs::read_dir(folder).ok())
            .into_iter()
            .flatten()
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.is_file() && is_wav(path))
            .collect();
        sounds.sort();
        let default = match sounds.iter().position(|path| *path == self.sound) {
            Some(index) => index,
            None => {
                sounds.insert(0, self.sound.clone());
                0
            }
        };
        (sounds, default)
    }

    /// Applies explicit ray budgets to the default engine configuration.
    pub(super) fn engine_config(&self, sample_rate: u32) -> EngineConfig {
        let mut config = engine_config(sample_rate);
        if let Some(rays) = self.rays {
            config.acoustics.listener_ray_count = rays;
        }
        if let Some(bounces) = self.bounces {
            config.acoustics.max_bounces = bounces;
        }
        config
    }

    /// Prints supported options without requiring device resources.
    pub(super) fn print_help() {
        println!(concat!(
            "Spatial audio sandbox\n\n",
            "  --list-scenes                 List the scene catalog\n",
            "  --benchmark-root=PATH         Root of the optional BRAS fixtures\n",
            "  --scene=ID                    Initial scene (default: editable)\n",
            "  --sound=PATH                  WAV new sources play; the other WAV\n",
            "                                files in its folder are offered too\n",
            "  --volume=GAIN                 Dry-sound gain (default: 0.6)\n",
            "  --diffraction-radius=METERS   Edge-strip width (default: 1.25)\n",
            "  --rays=COUNT                  Listener rays (default: 1000000)\n",
            "  --bounces=COUNT               Path interaction limit (default: 3)\n",
            "  --camera-stress-seconds=N     Run automated camera motion\n",
            "  --frame-report=PATH           Export measured frame times\n",
            "  --help                        Show this help"
        ));
    }
}

fn parse<T: FromStr>(name: &str, value: &str) -> SoundResult<T> {
    value
        .parse()
        .map_err(|_| SoundError::invalid_argument(format!("invalid {name}: {value}")))
}

#[cfg(test)]
#[path = "../../tests/unit/app/config.rs"]
mod tests;
