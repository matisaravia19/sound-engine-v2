//! Debug snapshots: everything needed to reproduce what the listener hears
//! at one moment, written to disk for offline analysis.
use super::PlaygroundState;
use super::audio::AudioSession;
use super::geometry::to_glam;
use glam::Vec3;
use raylib::prelude::*;
use sound_engine::core::error::SoundResult;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Folder, under the working directory, that receives one subfolder per
/// snapshot.
const SNAPSHOT_ROOT: &str = "debug-snapshots";

/// Engine settings the snapshot records, fixed at startup.
pub(super) struct SnapshotSettings {
    /// Output sample rate of the impulse responses.
    pub sample_rate: u32,
    /// Listener rays per impulse response.
    pub rays: u32,
    /// Path interaction limit.
    pub bounces: u32,
    /// Seed of the ray sampling, so a snapshot can be rebuilt exactly.
    pub sampling_seed: u32,
    /// Impulse-response length in samples.
    pub ir_samples: u32,
    /// Width of the diffraction strips in meters.
    pub diffraction_radius: f32,
    /// The engine reuses a cached IR for a listener within this distance of
    /// the pose it was built for, so the IR a snapshot saves may belong to a
    /// nearby pose.
    pub cache_reuse_meters: f32,
    /// Smallest dot product between orientation axes for that reuse.
    pub cache_orientation_dot: f32,
}

/// Writes `snapshot.json` (scene, poses, settings) and `ir.csv` (the
/// impulse response for the active listener and the source, the one the
/// voices play: possibly a cached one built within the cache's reuse distance)
/// into a new folder, and returns that folder. Building the IR waits for any background
/// build, so the frame may stall briefly.
pub(super) fn write_snapshot(
    audio: &mut AudioSession,
    state: &PlaygroundState,
    camera: &Camera3D,
    settings: &SnapshotSettings,
) -> SoundResult<PathBuf> {
    let unix_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis())
        .unwrap_or_default();
    let folder = Path::new(SNAPSHOT_ROOT).join(format!("snapshot-{unix_ms}"));
    std::fs::create_dir_all(&folder)?;

    let pose = state.active_listener_pose(camera);
    let source = state.point_source();
    // The background builder uses the same scene, settings and seed, so this
    // is the response the voices play at this pose.
    let ir = audio.engine.build_impulse_response(source, pose)?;

    let entry = &state.scene.catalog()[state.scene.index()];
    let pair = state
        .scene
        .benchmark()
        .map(|scene| scene.pair().name.clone());
    let mut json = String::new();
    let _ = writeln!(json, "{{");
    let _ = writeln!(json, "  \"unix_ms\": {unix_ms},");
    let _ = writeln!(json, "  \"scene_id\": {},", quoted(&entry.id));
    let _ = writeln!(json, "  \"scene_title\": {},", quoted(&entry.title));
    let _ = writeln!(
        json,
        "  \"benchmark_pair\": {},",
        pair.as_deref().map_or("null".to_owned(), quoted)
    );
    let _ = writeln!(
        json,
        "  \"playback_mode\": {},",
        quoted(state.scene.playback_mode().label())
    );
    let _ = writeln!(
        json,
        "  \"listener_mode\": {},",
        quoted(state.listener.mode().label())
    );
    let _ = writeln!(
        json,
        "  \"listener_label\": {},",
        quoted(state.scene.listener_label())
    );
    let _ = writeln!(
        json,
        "  \"source_label\": {},",
        quoted(state.scene.source_label())
    );
    let _ = writeln!(json, "  \"listener\": {{");
    let _ = writeln!(json, "    \"position\": {},", vector(pose.position));
    let _ = writeln!(json, "    \"forward\": {},", vector(pose.forward));
    let _ = writeln!(json, "    \"up\": {}", vector(pose.up));
    let _ = writeln!(json, "  }},");
    let _ = writeln!(json, "  \"source_position\": {},", vector(source.position));
    let _ = writeln!(
        json,
        "  \"red_sphere_position\": {},",
        vector(to_glam(state.scene.listener_position()))
    );
    let _ = writeln!(json, "  \"camera\": {{");
    let _ = writeln!(
        json,
        "    \"position\": {},",
        vector(to_glam(camera.position))
    );
    let _ = writeln!(json, "    \"target\": {}", vector(to_glam(camera.target)));
    let _ = writeln!(json, "  }},");
    let _ = writeln!(json, "  \"settings\": {{");
    let _ = writeln!(json, "    \"sample_rate\": {},", settings.sample_rate);
    let _ = writeln!(json, "    \"rays\": {},", settings.rays);
    let _ = writeln!(json, "    \"bounces\": {},", settings.bounces);
    let _ = writeln!(json, "    \"sampling_seed\": {},", settings.sampling_seed);
    let _ = writeln!(json, "    \"ir_samples\": {},", settings.ir_samples);
    let _ = writeln!(
        json,
        "    \"diffraction_radius\": {},",
        settings.diffraction_radius
    );
    let _ = writeln!(
        json,
        "    \"cache_reuse_meters\": {},",
        settings.cache_reuse_meters
    );
    let _ = writeln!(
        json,
        "    \"cache_orientation_dot\": {}",
        settings.cache_orientation_dot
    );
    let _ = writeln!(json, "  }},");
    let _ = writeln!(json, "  \"ir\": {{");
    let _ = writeln!(json, "    \"file\": \"ir.csv\",");
    let _ = writeln!(json, "    \"sample_rate\": {},", ir.sample_rate);
    let _ = writeln!(json, "    \"energy\": {},", ir.energy);
    let _ = writeln!(
        json,
        "    \"scene_version\": {}",
        quoted(&format!("{:?}", ir.scene_version))
    );
    let _ = writeln!(json, "  }}");
    let _ = writeln!(json, "}}");
    std::fs::write(folder.join("snapshot.json"), json)?;

    let mut csv = String::with_capacity(ir.samples.len() * 24);
    csv.push_str("sample,left,right\n");
    for (index, sample) in ir.samples.iter().enumerate() {
        let _ = writeln!(csv, "{index},{:e},{:e}", sample.left, sample.right);
    }
    std::fs::write(folder.join("ir.csv"), csv)?;
    Ok(folder)
}

fn vector(value: Vec3) -> String {
    format!("[{}, {}, {}]", value.x, value.y, value.z)
}

fn quoted(text: &str) -> String {
    format!("{text:?}")
}
