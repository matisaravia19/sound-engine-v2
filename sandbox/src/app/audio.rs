//! The running engine with the sandbox's sources and their voices.
use glam::Vec3;
use sound_engine::auralization::{SoundId, VoiceId};
use sound_engine::core::error::SoundResult;
use sound_engine::playback::PlaybackConfig;
use sound_engine::{ListenerPose, PointSource, SoundEngine, SoundSourceId};
use std::path::Path;

/// Owns the engine, its player and the sources, all playing one dry sound.
/// Dropping it stops playback.
pub(super) struct AudioSession {
    /// Engine used for scene and listener updates; its worker owns GPU work.
    pub(super) engine: SoundEngine,
    sound: SoundId,
    gain: f32,
    sources: Vec<Source>,
}

/// One engine source and the voices started from it.
struct Source {
    id: SoundSourceId,
    position: Vec3,
    /// Voices started since the last stop; some may have finished.
    voices: Vec<VoiceId>,
}

impl AudioSession {
    /// Loads the dry sound and starts the player, with no sources yet.
    pub(super) fn new(mut engine: SoundEngine, sound_path: &Path, gain: f32) -> SoundResult<Self> {
        let sound = engine.load_wav_sound(sound_path)?;
        engine.start_sound_player(PlaybackConfig {
            prefill_blocks: 3,
            max_queue_seconds: 0.064,
        })?;
        Ok(Self {
            engine,
            sound,
            gain,
            sources: Vec::new(),
        })
    }

    /// Source positions, in creation order.
    pub(super) fn positions(&self) -> Vec<Vec3> {
        self.sources.iter().map(|source| source.position).collect()
    }

    /// Adds a source at `position`.
    pub(super) fn add_source(&mut self, position: Vec3) -> SoundResult<()> {
        let id = self
            .engine
            .create_sound_source(PointSource::new(position))?;
        self.sources.push(Source {
            id,
            position,
            voices: Vec::new(),
        });
        Ok(())
    }

    /// Moves source `index`; its playing voices follow it.
    pub(super) fn move_source(&mut self, index: usize, position: Vec3) -> SoundResult<()> {
        let source = &mut self.sources[index];
        self.engine
            .update_sound_source(source.id, PointSource::new(position))?;
        source.position = position;
        Ok(())
    }

    /// Stops the voices of source `index` and removes it.
    pub(super) fn remove_source(&mut self, index: usize) -> SoundResult<()> {
        // The engine refuses to remove a source an active voice still uses.
        for voice in std::mem::take(&mut self.sources[index].voices) {
            self.engine.stop_voice(voice)?;
        }
        self.engine.remove_sound_source(self.sources[index].id)?;
        self.sources.remove(index);
        Ok(())
    }

    /// Replaces every source with one at each of `positions`.
    pub(super) fn reset_sources(&mut self, positions: &[Vec3]) -> SoundResult<()> {
        while !self.sources.is_empty() {
            self.remove_source(self.sources.len() - 1)?;
        }
        positions
            .iter()
            .try_for_each(|&position| self.add_source(position))
    }

    /// Starts the sound once from every source, heard at `listener`.
    pub(super) fn play(&mut self, listener: ListenerPose) -> SoundResult<()> {
        self.engine.set_listener_pose(listener)?;
        for source in &mut self.sources {
            let voice = self.engine.play_sound(self.sound, source.id, self.gain)?;
            source.voices.push(voice);
        }
        Ok(())
    }

    /// Stops every voice.
    pub(super) fn stop(&mut self) -> SoundResult<()> {
        for source in &mut self.sources {
            for voice in std::mem::take(&mut source.voices) {
                self.engine.stop_voice(voice)?;
            }
        }
        Ok(())
    }
}
