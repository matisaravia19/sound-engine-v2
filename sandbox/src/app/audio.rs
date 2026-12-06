//! The running engine with the sandbox's sources, their sounds and voices.
use glam::Vec3;
use sound_engine::auralization::{SoundId, VoiceId};
use sound_engine::core::error::SoundResult;
use sound_engine::playback::PlaybackConfig;
use sound_engine::{ListenerPose, PointSource, SoundEngine, SoundSourceId};
use std::path::PathBuf;

/// Owns the engine, its player and the sources, each playing one of the
/// offered dry sounds. Dropping it stops playback.
pub(super) struct AudioSession {
    /// Engine used for scene and listener updates; its worker owns GPU work.
    pub(super) engine: SoundEngine,
    sounds: Vec<Sound>,
    /// Sound a new source starts with, as an index into `sounds`.
    default_sound: usize,
    gain: f32,
    sources: Vec<Source>,
}

/// A WAV file a source can play, read the first time one plays it.
struct Sound {
    name: String,
    path: PathBuf,
    id: Option<SoundId>,
}

/// One engine source, its sound and the voices started from it.
struct Source {
    id: SoundSourceId,
    position: Vec3,
    /// Index into the session's sounds.
    sound: usize,
    /// Voices started since the last stop; some may have finished.
    voices: Vec<VoiceId>,
}

impl AudioSession {
    /// Starts the player with no sources. `sounds` are the WAV files offered;
    /// new sources play `sounds[default_sound]`.
    pub(super) fn new(
        mut engine: SoundEngine,
        sounds: Vec<PathBuf>,
        default_sound: usize,
        gain: f32,
    ) -> SoundResult<Self> {
        engine.start_sound_player(PlaybackConfig {
            prefill_blocks: 3,
            max_queue_seconds: 0.064,
        })?;
        let sounds = sounds
            .into_iter()
            .map(|path| Sound {
                name: path
                    .file_stem()
                    .map(|stem| stem.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                path,
                id: None,
            })
            .collect();
        Ok(Self {
            engine,
            sounds,
            default_sound,
            gain,
            sources: Vec::new(),
        })
    }

    /// Names of the offered sounds, in the order source sounds index them.
    pub(super) fn sound_names(&self) -> Vec<String> {
        self.sounds.iter().map(|sound| sound.name.clone()).collect()
    }

    /// Source positions, in creation order.
    pub(super) fn positions(&self) -> Vec<Vec3> {
        self.sources.iter().map(|source| source.position).collect()
    }

    /// The sound index of every source, in creation order.
    pub(super) fn source_sounds(&self) -> Vec<usize> {
        self.sources.iter().map(|source| source.sound).collect()
    }

    /// Adds a source at `position`, playing the default sound.
    pub(super) fn add_source(&mut self, position: Vec3) -> SoundResult<()> {
        let id = self
            .engine
            .create_sound_source(PointSource::new(position))?;
        self.sources.push(Source {
            id,
            position,
            sound: self.default_sound,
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

    /// Sets the sound source `index` plays from its next start on.
    pub(super) fn set_sound(&mut self, index: usize, sound: usize) {
        self.sources[index].sound = sound.min(self.sounds.len().saturating_sub(1));
    }

    /// Stops the voices of source `index` and removes it.
    pub(super) fn remove_source(&mut self, index: usize) -> SoundResult<()> {
        // The engine refuses to remove a source an active voice still uses.
        self.stop_source(index)?;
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

    /// Starts source `index`'s sound once, heard at `listener`.
    pub(super) fn play_source(&mut self, index: usize, listener: ListenerPose) -> SoundResult<()> {
        self.engine.set_listener_pose(listener)?;
        let sound = self.loaded_sound(self.sources[index].sound)?;
        let source = &mut self.sources[index];
        let voice = self.engine.play_sound(sound, source.id, self.gain)?;
        source.voices.push(voice);
        Ok(())
    }

    /// Starts every source's sound once, heard at `listener`.
    pub(super) fn play(&mut self, listener: ListenerPose) -> SoundResult<()> {
        (0..self.sources.len()).try_for_each(|index| self.play_source(index, listener))
    }

    /// Stops the voices of source `index`.
    pub(super) fn stop_source(&mut self, index: usize) -> SoundResult<()> {
        for voice in std::mem::take(&mut self.sources[index].voices) {
            self.engine.stop_voice(voice)?;
        }
        Ok(())
    }

    /// Stops every voice.
    pub(super) fn stop(&mut self) -> SoundResult<()> {
        (0..self.sources.len()).try_for_each(|index| self.stop_source(index))
    }

    /// The engine id of sound `index`, reading its file on first use.
    fn loaded_sound(&mut self, index: usize) -> SoundResult<SoundId> {
        let sound = &mut self.sounds[index];
        if let Some(id) = sound.id {
            return Ok(id);
        }
        let id = self.engine.load_wav_sound(&sound.path)?;
        sound.id = Some(id);
        Ok(id)
    }
}
