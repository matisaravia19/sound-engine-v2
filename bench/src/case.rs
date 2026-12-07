//! What a benchmark case is and what it can ask of the engine.

use glam::Vec3;
use sound_engine::acoustics::{
    AcousticPipeline, AcousticPipelineConfig, AcousticQuery, BandResponse,
};
use sound_engine::core::config::{AcousticsConfig, OutputChannels, SoundConfig};
use sound_engine::core::error::{SoundError, SoundResult};
use sound_engine::gpu::backend::VkBackend;
use sound_engine::scene::{SceneDescription, SceneManager};
use sound_engine::{ListenerPose, PointSource};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Engine settings one run of the suite uses. A sweep runs every case once
/// per combination of settings.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Listener rays per trace.
    pub rays: u32,
    /// Frequency bands the tracer carries, 1 to 8.
    pub bands: u32,
    /// Output sample rate in hertz.
    pub sample_rate: u32,
    /// Strip width of every diffraction edge; `None` keeps each case's own.
    pub radius: Option<f32>,
    /// Reflection order of every trace; `None` keeps each case's own, which
    /// is the order its exact response needs.
    pub bounces: Option<u32>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            rays: 1 << 20,
            bands: 8,
            sample_rate: 48_000,
            radius: None,
            bounces: None,
        }
    }
}

/// One number a case produced, with what it should be.
///
/// With `expected`, the check is `|value - expected| <= tolerance`; without
/// it, `tolerance` is an upper limit on `value`. No tolerance means the
/// value is only reported.
#[derive(Debug, Clone)]
pub struct Measurement {
    /// What was measured, such as `level 500 Hz`.
    pub quantity: String,
    /// Unit of `value`.
    pub unit: &'static str,
    /// The measured value.
    pub value: f64,
    /// The exact value, when there is one.
    pub expected: Option<f64>,
    /// Allowed deviation from `expected`, or upper limit without it.
    pub tolerance: Option<f64>,
}

impl Measurement {
    /// A value compared with its exact counterpart.
    pub fn near(
        quantity: impl Into<String>,
        unit: &'static str,
        value: f64,
        expected: f64,
        tolerance: Option<f64>,
    ) -> Self {
        Self {
            quantity: quantity.into(),
            unit,
            value,
            expected: Some(expected),
            tolerance,
        }
    }

    /// A value that must not exceed `limit`.
    pub fn at_most(
        quantity: impl Into<String>,
        unit: &'static str,
        value: f64,
        limit: f64,
    ) -> Self {
        Self {
            quantity: quantity.into(),
            unit,
            value,
            expected: None,
            tolerance: Some(limit),
        }
    }

    /// A value that is only reported.
    pub fn report(quantity: impl Into<String>, unit: &'static str, value: f64) -> Self {
        Self {
            quantity: quantity.into(),
            unit,
            value,
            expected: None,
            tolerance: None,
        }
    }

    /// `value - expected`, when there is an exact value.
    pub fn error(&self) -> Option<f64> {
        self.expected.map(|expected| self.value - expected)
    }

    /// Whether the check passed; `None` for a reported value.
    pub fn passed(&self) -> Option<bool> {
        let tolerance = self.tolerance?;
        Some(match self.error() {
            Some(error) => error.abs() <= tolerance,
            None => self.value <= tolerance,
        })
    }
}

/// The body of a case: everything it measures in one run.
pub type CaseFn = Box<dyn Fn(&Context) -> SoundResult<Vec<Measurement>>>;

/// One benchmark case.
pub struct Case {
    /// Unique name, used to select it.
    pub name: String,
    /// Group it belongs to, such as `reflection`.
    pub group: &'static str,
    /// Whether the result depends on the ray sampling seed; unseeded cases
    /// run once per settings.
    pub seeded: bool,
    /// The measurement.
    pub run: CaseFn,
    /// What the case traces, for viewing it; `None` for cases that trace
    /// no scene, such as the convolution and timing cases.
    pub scene: Option<CaseScene>,
}

/// The scene a case traces and the source/listener pairs it traces it at.
#[derive(Clone)]
pub struct CaseScene {
    /// The traced scene.
    pub description: SceneDescription,
    /// Source and listener positions in meters, in trace order.
    pub pairs: Vec<(Vec3, Vec3)>,
}

impl CaseScene {
    /// The scene of `trace`, traced at `pairs`.
    pub fn new(trace: &Trace, pairs: Vec<(Vec3, Vec3)>) -> Self {
        Self {
            description: trace.scene.clone(),
            pairs,
        }
    }
}

/// A trace a case asks for.
#[derive(Clone)]
pub struct Trace {
    /// The scene.
    pub scene: SceneDescription,
    /// Reflection order the exact response needs.
    pub bounces: u32,
    /// Impulse-response length in seconds.
    pub seconds: f64,
    /// Whether air absorbs sound.
    pub air_absorption: bool,
}

impl Trace {
    /// A trace of `scene` without air absorption.
    pub fn new(scene: SceneDescription, bounces: u32, seconds: f64) -> Self {
        Self {
            scene,
            bounces,
            seconds,
            air_absorption: false,
        }
    }
}

/// What a case runs against: the GPU, the settings and the seed, with the
/// pipelines it built so far.
pub struct Context<'a> {
    /// The GPU backend.
    pub gpu: &'a Arc<VkBackend>,
    /// Settings of this run.
    pub settings: &'a Settings,
    /// Ray sampling seed of this run.
    pub seed: u32,
    pipelines: RefCell<HashMap<(u32, u32, bool), AcousticPipeline>>,
    traced: Cell<(Duration, u32)>,
}

impl<'a> Context<'a> {
    /// A context with no pipelines yet.
    pub fn new(gpu: &'a Arc<VkBackend>, settings: &'a Settings, seed: u32) -> Self {
        Self {
            gpu,
            settings,
            seed,
            pipelines: RefCell::default(),
            traced: Cell::default(),
        }
    }

    /// Mono impulse response at `listener` from a source at `source`.
    pub fn trace(&self, trace: &Trace, source: Vec3, listener: Vec3) -> SoundResult<Vec<f32>> {
        Ok(self.trace_all(trace, &[(source, listener)])?.remove(0))
    }

    /// Mono impulse responses of several source/listener pairs in one scene.
    pub fn trace_all(&self, trace: &Trace, poses: &[(Vec3, Vec3)]) -> SoundResult<Vec<Vec<f32>>> {
        self.with_pipeline(trace, |pipeline, scene| {
            poses
                .iter()
                .enumerate()
                .map(|(index, &(source, listener))| {
                    let started = Instant::now();
                    let ir = pipeline.build_ir(self.gpu, scene, query(index, source, listener))?;
                    let (total, count) = self.traced.get();
                    self.traced.set((total + started.elapsed(), count + 1));
                    let samples: Vec<f32> = ir.samples.iter().map(|sample| sample.left).collect();
                    if samples.iter().any(|v| !v.is_finite()) {
                        return Err(SoundError::invalid_state("the traced IR is not finite"));
                    }
                    Ok(samples)
                })
                .collect()
        })
    }

    /// Band amplitudes of one trace before synthesis, arrival by arrival.
    pub fn trace_bands(
        &self,
        trace: &Trace,
        source: Vec3,
        listener: Vec3,
    ) -> SoundResult<BandResponse> {
        self.with_pipeline(trace, |pipeline, scene| {
            pipeline.trace_bands(self.gpu, scene, query(0, source, listener))
        })
    }

    /// Wall time of `count` traces of one pose after one warm-up trace, with
    /// the IR left on the GPU as the engine uses it.
    pub fn time_traces(
        &self,
        trace: &Trace,
        source: Vec3,
        listener: Vec3,
        count: usize,
    ) -> SoundResult<Vec<Duration>> {
        self.with_pipeline(trace, |pipeline, scene| {
            pipeline.build_ir_gpu(self.gpu, scene, query(0, source, listener))?;
            (0..count)
                .map(|_| {
                    let started = Instant::now();
                    pipeline.build_ir_gpu(self.gpu, scene, query(0, source, listener))?;
                    Ok(started.elapsed())
                })
                .collect()
        })
    }

    /// Loads the scene with the settings applied and runs `body` with the
    /// pipeline for this trace, built on first use.
    fn with_pipeline<T>(
        &self,
        trace: &Trace,
        body: impl FnOnce(&AcousticPipeline, &mut SceneManager) -> SoundResult<T>,
    ) -> SoundResult<T> {
        let settings = self.settings;
        let mut scene_description = trace.scene.clone();
        if let Some(radius) = settings.radius {
            for edge in &mut scene_description.diffraction_edges {
                edge.diffraction_radius = radius;
            }
        }
        let mut scene = SceneManager::new();
        scene.load(scene_description)?;
        let bounces = settings.bounces.unwrap_or(trace.bounces);
        let samples = (trace.seconds * f64::from(settings.sample_rate)).ceil() as u32;
        let key = (bounces, samples, trace.air_absorption);
        let mut pipelines = self.pipelines.borrow_mut();
        let pipeline = match pipelines.entry(key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let config = AcousticPipelineConfig {
                    sound: SoundConfig {
                        output_channels: OutputChannels::Mono,
                        sample_rate: settings.sample_rate,
                        ir_num_samples: samples,
                    },
                    tracing: AcousticsConfig {
                        listener_ray_count: settings.rays,
                        max_bounces: bounces,
                        minimum_throughput: 0.0,
                        sampling_seed: self.seed,
                        air_absorption: trace.air_absorption,
                        band_count: settings.bands,
                    },
                    head_model: Default::default(),
                };
                entry.insert(AcousticPipeline::new(self.gpu, config)?)
            }
        };
        body(pipeline, &mut scene)
    }

    /// Mean wall time per trace so far, and the number of traces.
    pub fn trace_time(&self) -> (Duration, u32) {
        let (total, count) = self.traced.get();
        (total / count.max(1), count)
    }
}

/// A query from `source` to a mono listener at `listener`.
fn query(index: usize, source: Vec3, listener: Vec3) -> AcousticQuery {
    AcousticQuery {
        query_id: index as u32,
        source: PointSource::new(source),
        listener: ListenerPose::new(listener, -Vec3::Z, Vec3::Y),
    }
}
