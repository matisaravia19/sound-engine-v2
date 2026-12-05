use super::*;
use crate::acoustics::PointSource;
use crate::auralization::SoundAsset;
use crate::core::config::*;
use crate::core::error::ErrorCode;
use crate::engine::{EngineMode, SoundEngine};
use crate::playback::TestPlaybackControl;
use crate::scene::{Material, SceneDescription, SceneUpdate, SceneUpdates};
use glam::Vec3;
use std::time::{Duration, Instant};

#[test]
fn panicking_worker_publishes_failure_without_stale_voices() {
    let status = Arc::new(RuntimeStatus::new(3));
    let worker_status = status.clone();
    let worker = thread::spawn(move || {
        let _guard = PanicStatusGuard(&worker_status);
        panic!("simulated playback panic");
    });
    assert!(worker.join().is_err());
    assert_eq!(status.active_voices.load(Ordering::Acquire), 0);
    assert!(
        status
            .check_error()
            .unwrap_err()
            .to_string()
            .contains("panicked")
    );
}

#[test]
#[ignore = "requires Vulkan; uses simulated audio callbacks; run serially"]
fn audit_runtime_handoff_status_failure_recovery_and_drop() {
    let mut core = Box::new(EngineCore::new(runtime_config()).unwrap());
    let device = core.device_lifetime();
    let short = core
        .insert_sound(SoundAsset::from_mono_samples(48_000, vec![0.01; 256]).unwrap())
        .unwrap();
    let long = core
        .insert_sound(SoundAsset::from_mono_samples(48_000, vec![0.01; 16384]).unwrap())
        .unwrap();

    let failed = EngineRuntime::start_with_player(core, || {
        Err(SoundError::backend_unavailable("simulated startup failure"))
    })
    .err()
    .unwrap();
    assert!(
        failed
            .error
            .to_string()
            .contains("simulated startup failure")
    );
    let mut core = failed.core;
    assert_eq!(core.sample_rate(), 48_000);

    // Test publication at the acknowledgment boundary, before any render can
    // independently publish the same count and hide a stale-command snapshot.
    let status = RuntimeStatus::new(0);
    let (command, response) = EngineCommand::request(move |core| {
        core.create_sound_source(PointSource::new(Vec3::X))
            .and_then(|source| core.play_sound(short, source, 1.0))
    });
    assert!(!handle_command(command, &mut core, &status));
    let voice = response.recv().unwrap().unwrap();
    assert_eq!(status.active_voices.load(Ordering::Acquire), 1);
    let (command, response) = EngineCommand::request(move |core| {
        core.stop_voice(voice);
        Ok(())
    });
    assert!(!handle_command(command, &mut core, &status));
    response.recv().unwrap().unwrap();
    assert_eq!(status.active_voices.load(Ordering::Acquire), 0);

    let (runtime, control) = start_headless(core);
    assert_eq!(runtime.active_voice_count(), 0);
    let voice = runtime
        .request(move |core| {
            core.create_sound_source(PointSource::new(Vec3::X))
                .and_then(|source| core.play_sound(long, source, 1.0))
        })
        .unwrap();
    assert_eq!(runtime.active_voice_count(), 1);
    wait_until(|| control.queued_samples() == 128);
    control.fail(SoundError::backend_unavailable(
        "simulated device disconnect",
    ));
    wait_until(|| !runtime.is_running());
    let error = runtime
        .request(|core| core.create_sound_source(PointSource::new(Vec3::X)))
        .unwrap_err();
    assert!(error.to_string().contains("simulated device disconnect"));
    let (mut core, result) = runtime.stop().unwrap();
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("simulated device disconnect")
    );
    assert_eq!(core.active_voice_count(), 1);
    core.stop_voice(voice);

    let (runtime, _control) = start_headless(core);
    let mailbox = runtime.pending_listener.clone();
    assert!(
        thread::spawn(move || {
            let _guard = mailbox.lock().unwrap();
            panic!("simulated listener writer panic");
        })
        .join()
        .is_err()
    );
    // The worker applies a pending pose before every command, so the first
    // request after the poisoning fails before its operation runs.
    let error = runtime
        .request(move |core| {
            core.create_sound_source(PointSource::new(Vec3::X))
                .and_then(|source| core.play_sound(long, source, 1.0))
        })
        .unwrap_err();
    assert_eq!(error.code(), crate::core::error::ErrorCode::PoisonedLock);
    wait_until(|| !runtime.is_running());
    let (mut core, result) = runtime.stop().unwrap();
    assert_eq!(
        result.unwrap_err().code(),
        crate::core::error::ErrorCode::PoisonedLock
    );
    assert_eq!(core.active_voice_count(), 0);

    // Restart with an existing voice, then drive real queue callbacks until its
    // dry samples and convolution tail finish. Status reads must not block.
    core.create_sound_source(PointSource::new(Vec3::X))
        .and_then(|source| core.play_sound(short, source, 1.0))
        .unwrap();
    let (runtime, control) = start_headless(core);
    assert_eq!(runtime.active_voice_count(), 1);
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut output = [0.0; 128];
    while runtime.active_voice_count() != 0 {
        assert!(Instant::now() < deadline, "voice did not finish");
        control.drain(&mut output);
        assert!(output.iter().all(|sample| sample.is_finite()));
        thread::sleep(Duration::from_millis(1));
    }
    let (mut core, result) = runtime.stop().unwrap();
    result.unwrap();
    assert_eq!(core.active_voice_count(), 0);
    core.create_sound_source(PointSource::new(Vec3::X))
        .and_then(|source| core.play_sound(long, source, 1.0))
        .unwrap();
    let (runtime, control) = start_headless(core);
    wait_until(|| control.queued_samples() == 128);
    drop(runtime);
    assert!(
        device.upgrade().is_none(),
        "runtime drop retained the device owner"
    );
}

#[test]
#[ignore = "requires Vulkan; uses simulated audio callbacks; run serially"]
fn facade_routes_owned_requests_and_recovers_direct_rendering_after_stop() {
    let core = Box::new(EngineCore::new(runtime_config()).unwrap());
    let device = core.device_lifetime();
    let mut engine = SoundEngine::from_core(core);
    let control = start_engine_headless(&mut engine);
    let EngineMode::Runtime(runtime) = engine.mode.as_ref().unwrap() else {
        unreachable!();
    };
    let listener_mailbox = runtime.pending_listener.clone();
    assert_eq!(
        (
            engine.sample_rate(),
            engine.block_size(),
            engine.output_channels()
        ),
        (48_000, 64, 2)
    );
    assert_eq!(
        engine
            .start_sound_player(PlaybackConfig::default())
            .unwrap_err()
            .code(),
        ErrorCode::InvalidState
    );

    let version = engine.load_scene(SceneDescription::default()).unwrap();
    let updated = engine
        .apply_scene_updates(SceneUpdates {
            updates: vec![SceneUpdate::AddMaterial(Material {
                id: 1,
                absorption: [0.2; 8],
                scattering: [0.0; 8],
                transmission: [0.0; 8],
                transmission_phase: [0.0; 8],
                reflection_phase: [0.0; 8],
            })],
        })
        .unwrap();
    assert!(updated > version);
    let sound = engine
        .insert_sound(SoundAsset::from_mono_samples(48_000, vec![0.01; 16384]).unwrap())
        .unwrap();
    let source = engine
        .create_sound_source(PointSource::new(Vec3::X))
        .unwrap();
    let invalid = PointSource::new(Vec3::new(0.0, f32::NAN, 0.0));
    assert_eq!(
        engine
            .update_sound_source(source, invalid)
            .unwrap_err()
            .code(),
        ErrorCode::InvalidArgument
    );
    assert!(engine.is_sound_player_running());
    engine
        .update_sound_source(source, PointSource::new(Vec3::Y))
        .unwrap();
    engine
        .set_listener_pose(ListenerPose::new(Vec3::Z, Vec3::Z, Vec3::Y))
        .unwrap();
    assert!(listener_mailbox.lock().unwrap().is_some());
    // The next request runs after the worker has applied the pending pose.
    engine
        .update_sound_source(source, PointSource::new(Vec3::Y))
        .unwrap();
    assert!(listener_mailbox.lock().unwrap().is_none());
    let ir = engine
        .build_impulse_response(PointSource::new(Vec3::Y), ListenerPose::default())
        .unwrap();
    assert_eq!(ir.scene_version, updated);
    assert_eq!(ir.samples.len(), 1024);
    assert!(ir.energy.is_finite());

    let voice = engine.play_sound(sound, source, 1.0).unwrap();
    assert!(engine.has_active_voices());
    wait_until(|| control.queued_samples() == 128);
    // Shutdown must wake the full queue before waiting for ownership to return.
    engine.stop_sound_player().unwrap();
    engine.stop_sound_player().unwrap();
    assert!(!engine.is_sound_player_running());
    assert_eq!(engine.active_voice_count(), 1);
    let mut output = [f32::NAN; 128];
    engine.render_block(&mut output).unwrap();
    assert!(output.iter().all(|sample| sample.is_finite()));
    engine.stop_voice(voice).unwrap();
    engine.remove_sound_source(source).unwrap();
    assert!(!engine.has_active_voices());

    // Dropping the public facade must also join a worker blocked on queued audio.
    let control = start_engine_headless(&mut engine);
    engine
        .create_sound_source(PointSource::new(Vec3::X))
        .and_then(|source| engine.play_sound(sound, source, 1.0))
        .unwrap();
    wait_until(|| control.queued_samples() == 128);
    drop(engine);
    assert!(device.upgrade().is_none());
}

#[test]
#[ignore = "requires Vulkan; uses simulated audio callbacks; run serially"]
fn facade_retains_format_and_failure_after_worker_panic() {
    let core = Box::new(EngineCore::new(runtime_config()).unwrap());
    let device = core.device_lifetime();
    let mut engine = SoundEngine::from_core(core);
    let _control = start_engine_headless(&mut engine);
    let EngineMode::Runtime(runtime) = engine.mode.as_ref().unwrap() else {
        unreachable!();
    };
    let error = runtime
        .request::<()>(|_| panic!("simulated request panic"))
        .unwrap_err();
    assert!(error.to_string().contains("panicked"));
    let stopped = engine.stop_sound_player().unwrap_err();
    assert_eq!(stopped.to_string(), error.to_string());
    assert!(stopped.to_string().contains("panicked"));
    assert!(!engine.is_sound_player_running());
    assert!(!engine.has_active_voices());
    assert_eq!(engine.active_voice_count(), 0);
    assert!(device.upgrade().is_none());
    assert_eq!(
        (
            engine.sample_rate(),
            engine.block_size(),
            engine.output_channels()
        ),
        (48_000, 64, 2)
    );
    let errors = [
        engine.load_scene(SceneDescription::default()).unwrap_err(),
        engine
            .set_listener_pose(ListenerPose::default())
            .unwrap_err(),
        engine.render_block(&mut [0.0; 128]).unwrap_err(),
        engine
            .start_sound_player(PlaybackConfig::default())
            .unwrap_err(),
        engine.stop_sound_player().unwrap_err(),
    ];
    for error in errors {
        assert_eq!(error.code(), stopped.code());
        assert_eq!(error.to_string(), stopped.to_string());
    }
}

fn runtime_config() -> EngineConfig {
    EngineConfig {
        sound: SoundConfig {
            sample_rate: 48_000,
            output_channels: OutputChannels::Stereo,
            ir_num_samples: 1024,
        },
        acoustics: AcousticsConfig {
            listener_ray_count: 1,
            max_bounces: 0,
            minimum_throughput: 0.0,
            sampling_seed: 0,
            air: None,
            band_count: 8,
        },
        cache: Default::default(),
        head_model: Default::default(),
        auralization: AuralizationConfig {
            block_size: 64,
        },
    }
}

fn start_headless(core: Box<EngineCore>) -> (EngineRuntime, TestPlaybackControl) {
    let (sender, receiver) = mpsc::sync_channel(1);
    let runtime = EngineRuntime::start_with_player(core, move || {
        let (player, control) = SoundPlayer::test_player(128);
        sender.send(control).unwrap();
        Ok(player)
    })
    .unwrap_or_else(|error| panic!("{}", error.error));
    (runtime, receiver.recv().unwrap())
}

fn start_engine_headless(engine: &mut SoundEngine) -> TestPlaybackControl {
    let EngineMode::Direct(core) = engine.take_mode().unwrap() else {
        panic!("Expected direct ownership before starting playback");
    };
    let (runtime, control) = start_headless(core);
    engine.mode = Ok(EngineMode::Runtime(runtime));
    control
}

fn wait_until(mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !condition() {
        assert!(Instant::now() < deadline, "worker did not make progress");
        thread::sleep(Duration::from_millis(1));
    }
}
