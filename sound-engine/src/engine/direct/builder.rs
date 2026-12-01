//! Background IR builds for realtime playback.
//!
//! Building an IR (tracing, reading back and synthesizing it) takes longer
//! than the audio queue can cover, so realtime playback never builds one on
//! the audio thread. The audio thread posts the endpoints each voice wants
//! and picks up finished builds; this thread builds them one at a time,
//! always from the newest endpoints of a voice, rotating between voices.

use crate::acoustics::{AcousticsEngine, GpuIrSnapshot, ListenerPose, PointSource};
use crate::auralization::VoiceId;
use crate::core::error::{SoundError, SoundResult};
use crate::gpu::backend::VkBackend;
use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Instant;

/// Endpoints a voice's IR should be built for, and when they last changed.
#[derive(Clone, Copy)]
pub(super) struct BuildRequest {
    /// Source position the voice follows.
    pub(super) source: PointSource,
    /// Listener pose at the time of the request.
    pub(super) listener: ListenerPose,
    /// When the endpoints changed, for reporting update age.
    pub(super) requested_at: Instant,
}

/// A finished build for one voice.
pub(super) struct BuiltIr {
    /// GPU-resident IR for the requested endpoints.
    pub(super) snapshot: GpuIrSnapshot,
    /// When the endpoints it was built for changed.
    pub(super) requested_at: Instant,
    /// How long the build took on this thread, in milliseconds.
    pub(super) build_ms: f64,
}

/// Work shared between the audio thread and the builder.
#[derive(Default)]
struct BuildQueue {
    /// Newest wanted endpoints per voice; a newer request replaces an older
    /// one that has not started.
    wanted: BTreeMap<VoiceId, BuildRequest>,
    /// Newest finished build per voice, until the audio thread takes it.
    ready: BTreeMap<VoiceId, SoundResult<BuiltIr>>,
    /// Whether a build is running.
    building: bool,
    /// Voice built last, so builds rotate fairly between moving voices.
    last_voice: Option<VoiceId>,
    /// Set when the owner drops; the thread exits after its current build.
    stop: bool,
}

struct Shared {
    queue: Mutex<BuildQueue>,
    /// Signals new requests, finished builds and shutdown.
    changed: Condvar,
}

impl Shared {
    // A panic elsewhere leaves the queue consistent: every update is a single
    // insert, remove or flag write.
    fn lock(&self) -> MutexGuard<'_, BuildQueue> {
        self.queue.lock().unwrap_or_else(|error| error.into_inner())
    }
}

/// Owns the builder thread; dropping it stops the thread and waits for it.
/// The thread shares the acoustic engine and GPU backend, so the owner must
/// drop this before releasing either.
pub(super) struct SpatialBuilder {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl SpatialBuilder {
    /// Starts the builder thread on the shared acoustic engine.
    pub(super) fn start(
        acoustics: Arc<Mutex<AcousticsEngine>>,
        gpu: Arc<VkBackend>,
    ) -> SoundResult<Self> {
        let shared = Arc::new(Shared {
            queue: Mutex::new(BuildQueue::default()),
            changed: Condvar::new(),
        });
        let worker = shared.clone();
        let thread = std::thread::Builder::new()
            .name("sound-engine-ir-builder".to_owned())
            .spawn(move || build_loop(&worker, &acoustics, &gpu))
            .map_err(|error| {
                SoundError::external(format!("Could not start the IR builder thread: {error}"))
            })?;
        Ok(Self {
            shared,
            thread: Some(thread),
        })
    }

    /// Asks for a voice's IR at new endpoints, replacing a waiting request.
    pub(super) fn request(&self, voice: VoiceId, request: BuildRequest) {
        self.shared.lock().wanted.insert(voice, request);
        self.shared.changed.notify_all();
    }

    /// Drops waiting work and unclaimed results for a voice that ended.
    pub(super) fn forget(&self, voice: VoiceId) {
        let mut queue = self.shared.lock();
        queue.wanted.remove(&voice);
        queue.ready.remove(&voice);
    }

    /// Takes every finished build. Never waits for a build to finish.
    pub(super) fn take_ready(&self) -> BTreeMap<VoiceId, SoundResult<BuiltIr>> {
        std::mem::take(&mut self.shared.lock().ready)
    }

    /// Blocks until every request has been built.
    #[cfg(test)]
    pub(super) fn wait_until_idle(&self) {
        let mut queue = self.shared.lock();
        while !queue.wanted.is_empty() || queue.building {
            queue = self
                .shared
                .changed
                .wait(queue)
                .unwrap_or_else(|error| error.into_inner());
        }
    }
}

impl Drop for SpatialBuilder {
    fn drop(&mut self) {
        self.shared.lock().stop = true;
        self.shared.changed.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Builds requests until stopped. Holding the acoustic engine's lock for a
/// whole build keeps scene edits from landing in the middle of a trace.
fn build_loop(shared: &Shared, acoustics: &Mutex<AcousticsEngine>, gpu: &VkBackend) {
    loop {
        let (voice, request) = {
            let mut queue = shared.lock();
            loop {
                if queue.stop {
                    return;
                }
                let next = queue
                    .wanted
                    .keys()
                    .copied()
                    .find(|&voice| queue.last_voice.is_none_or(|last| voice > last))
                    .or_else(|| queue.wanted.keys().next().copied());
                if let Some(voice) = next {
                    let request = queue.wanted.remove(&voice).expect("voice was just found");
                    queue.building = true;
                    queue.last_voice = Some(voice);
                    break (voice, request);
                }
                queue = shared
                    .changed
                    .wait(queue)
                    .unwrap_or_else(|error| error.into_inner());
            }
        };
        let started = Instant::now();
        let result = acoustics
            .lock()
            .map_err(|_| SoundError::poisoned_lock("Acoustic engine lock is poisoned"))
            .and_then(|mut engine| {
                engine.build_impulse_response_gpu(gpu, request.source, request.listener)
            })
            .map(|snapshot| BuiltIr {
                snapshot,
                requested_at: request.requested_at,
                build_ms: started.elapsed().as_secs_f64() * 1000.0,
            });
        let mut queue = shared.lock();
        queue.building = false;
        queue.ready.insert(voice, result);
        drop(queue);
        shared.changed.notify_all();
    }
}
