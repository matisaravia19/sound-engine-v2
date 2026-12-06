//! The sandbox: the camera is the listener, the room is one from the
//! catalog, and any number of sources each play their own sound.
mod audio;
mod camera;
mod config;
mod render;
mod snapshot;
mod ui;

use crate::rooms::editable::EditableRoom;
use crate::rooms::{self, Entry, Loaded};
use audio::AudioSession;
use camera::{ListenerSync, looking_at};
use config::Options;
use glam::Vec3;
use raylib::prelude::*;
use render::Shaded;
use snapshot::{SnapshotScene, SnapshotSettings, write_snapshot};
use sound_engine::SoundEngine;
use sound_engine::core::error::{SoundError, SoundResult};
use sound_engine::playback::SoundPlayer;
use sound_engine::scene::SceneDescription;
use std::time::{Duration, Instant};
use ui::{Action, PanelState, PanelView};

/// How far in front of the camera a new or carried source sits, in meters.
const SOURCE_REACH: f32 = 1.5;
/// Shortest time between moves of a carried source sent to the engine.
const CARRY_INTERVAL: Duration = Duration::from_millis(50);

/// Everything the sandbox shows besides the engine and the camera.
struct App {
    catalog: Vec<Entry>,
    titles: Vec<String>,
    /// Index of the loaded entry.
    room: usize,
    loaded: Loaded,
    triangles: Vec<Shaded>,
    /// Index of the current pair, when the room has pairs.
    pair: Option<usize>,
    editable: EditableRoom,
    selected: usize,
    acoustics: bool,
    show_edges: bool,
    panel_open: bool,
    status: String,
    listener: ListenerSync,
    last_carry: Option<Instant>,
}

impl App {
    /// The scene the engine traces: the room, or nothing for distance only.
    fn traced(&self, description: &SceneDescription) -> SceneDescription {
        if self.acoustics {
            description.clone()
        } else {
            SceneDescription::default()
        }
    }

    /// Loads entry `index` into the engine, then puts the camera and the
    /// sources at its first pair, or at the editable room's start.
    fn select_room(
        &mut self,
        index: usize,
        audio: &mut AudioSession,
        camera: &mut Camera3D,
    ) -> SoundResult<()> {
        let loaded = self.catalog[index]
            .load(&self.editable)
            .map_err(|error| SoundError::external(error.to_string()))?;
        audio.engine.load_scene(self.traced(&loaded.description))?;
        self.triangles = render::triangles(&loaded.description);
        self.room = index;
        self.pair = (!loaded.pairs.is_empty()).then_some(0);
        self.loaded = loaded;
        self.status = format!(
            "{} ({} aristas de difraccion)",
            self.titles[index],
            self.loaded.description.diffraction_edges.len()
        );
        self.go_to_start(audio, camera)
    }

    /// Puts the camera at the current pair's listener, facing its source,
    /// with that source as the only one; the editable room has its own start.
    fn go_to_start(&mut self, audio: &mut AudioSession, camera: &mut Camera3D) -> SoundResult<()> {
        let (listener, source) = match self.pair {
            Some(index) => {
                let pair = &self.loaded.pairs[index];
                (pair.listener, pair.source)
            }
            None => self.editable.start(),
        };
        *camera = looking_at(listener, source);
        self.selected = 0;
        audio.reset_sources(&[source])?;
        self.sync_listener(audio, camera, true);
        Ok(())
    }

    /// Sends the camera pose to the engine when it moved enough, or at once
    /// when `immediate`.
    fn sync_listener(&mut self, audio: &mut AudioSession, camera: &Camera3D, immediate: bool) {
        let now = Instant::now();
        if let Some(pose) = self.listener.pending(camera, now, immediate) {
            match audio.engine.set_listener_pose(pose) {
                Ok(()) => self.listener.accepted(pose, now),
                Err(error) => self.status = format!("Error al mover el oyente: {error}"),
            }
        }
    }

    /// Moves the selected source in front of the camera, at most once per
    /// interval.
    fn carry(&mut self, audio: &mut AudioSession, camera: &Camera3D) {
        let now = Instant::now();
        if audio.positions().is_empty()
            || self
                .last_carry
                .is_some_and(|at| now.duration_since(at) < CARRY_INTERVAL)
        {
            return;
        }
        self.last_carry = Some(now);
        if let Err(error) = audio.move_source(self.selected, in_front(camera)) {
            self.status = format!("Error al mover la fuente: {error}");
        }
    }

    fn apply(
        &mut self,
        action: Action,
        audio: &mut AudioSession,
        camera: &mut Camera3D,
    ) -> SoundResult<()> {
        let count = audio.positions().len();
        match action {
            Action::TogglePanel => self.panel_open = !self.panel_open,
            Action::SelectRoom(index) => self.select_room(index, audio, camera)?,
            Action::StepPair(step) => {
                if let Some(index) = self.pair {
                    let count = self.loaded.pairs.len() as i32;
                    let index = (index as i32 + step).rem_euclid(count) as usize;
                    self.pair = Some(index);
                    self.go_to_start(audio, camera)?;
                    self.status = format!("Posicion {}", self.loaded.pairs[index].name);
                }
            }
            Action::EditRoom(edited) => {
                let description = edited.description();
                audio.engine.load_scene(self.traced(&description))?;
                self.editable = edited;
                self.triangles = render::triangles(&description);
                self.loaded.description = description;
            }
            Action::AddSource => {
                audio.add_source(in_front(camera))?;
                self.selected = count;
            }
            Action::RemoveSource if count > 0 => {
                audio.remove_source(self.selected)?;
                self.selected = self.selected.min(count.saturating_sub(2));
            }
            Action::RemoveSource => {}
            Action::SelectSource(index) => self.selected = index.min(count.saturating_sub(1)),
            Action::NextSource => self.selected = (self.selected + 1) % count.max(1),
            Action::SetSound(sound) if count > 0 => audio.set_sound(self.selected, sound),
            Action::PlaySelected if count > 0 => {
                audio.play_source(self.selected, camera::pose(camera))?;
                self.status = format!("Reproduciendo la fuente {}", self.selected + 1);
            }
            Action::StopSelected if count > 0 => {
                audio.stop_source(self.selected)?;
                self.status = format!("Fuente {} detenida", self.selected + 1);
            }
            Action::SetSound(_) | Action::PlaySelected | Action::StopSelected => {}
            Action::Play => {
                audio.play(camera::pose(camera))?;
                self.status = format!("Reproduciendo desde {count} fuentes");
            }
            Action::Stop => {
                audio.stop()?;
                self.status = "Detenido".into();
            }
            Action::SetAcoustics(on) => {
                self.acoustics = on;
                let description = self.loaded.description.clone();
                audio.engine.load_scene(self.traced(&description))?;
                self.status = if on {
                    "Acustica de la sala activada".into()
                } else {
                    "Solo distancia y direccion".into()
                };
            }
            Action::SetShowEdges(on) => self.show_edges = on,
            Action::Snapshot => {}
        }
        Ok(())
    }

    fn panel_view<'a>(
        &'a self,
        sources: &'a [Vec3],
        source_sounds: &'a [usize],
        sounds: &'a [String],
    ) -> PanelView<'a> {
        PanelView {
            rooms: &self.titles,
            room: self.room,
            editable: self.catalog[self.room]
                .is_editable()
                .then_some(self.editable),
            pair: self.pair.map(|index| {
                let pair = &self.loaded.pairs[index];
                (pair.name.as_str(), index, self.loaded.pairs.len())
            }),
            sources,
            source_sounds,
            sounds,
            selected: self.selected,
            acoustics: self.acoustics,
            show_edges: self.show_edges,
        }
    }
}

/// A point `SOURCE_REACH` in front of the camera.
fn in_front(camera: &Camera3D) -> Vec3 {
    let pose = camera::pose(camera);
    pose.position + pose.forward * SOURCE_REACH
}

/// Runs the sandbox and owns its audio worker.
pub(crate) fn run() -> SoundResult<()> {
    let options = Options::parse(std::env::args().skip(1))?;
    if options.help {
        Options::print_help();
        return Ok(());
    }
    let catalog = rooms::catalog(
        &options
            .benchmark_root
            .join("bras-extended-20260909/fixtures"),
    );
    if options.list_scenes {
        for entry in &catalog {
            println!("{}: {}", entry.id, entry.title);
        }
        return Ok(());
    }
    let start = match &options.scene {
        Some(id) => catalog
            .iter()
            .position(|entry| entry.id.eq_ignore_ascii_case(id))
            .ok_or_else(|| {
                SoundError::invalid_argument(format!("Unknown scene {id}; use --list-scenes"))
            })?,
        None => 0,
    };

    let sample_rate = SoundPlayer::default_output_sample_rate()?;
    let config = options.engine_config(sample_rate);
    println!(
        "Sandbox sample_rate={sample_rate}, rays={}, IR samples={}, playback_gain={}, diffraction_radius={}, bounces={}",
        config.acoustics.listener_ray_count,
        config.sound.ir_num_samples,
        options.volume,
        options.diffraction_radius,
        config.acoustics.max_bounces
    );
    let snapshot_settings = SnapshotSettings {
        sample_rate,
        rays: config.acoustics.listener_ray_count,
        bounces: config.acoustics.max_bounces,
        sampling_seed: config.acoustics.sampling_seed,
        ir_samples: config.sound.ir_num_samples,
        diffraction_radius: options.diffraction_radius,
        cache_reuse_meters: config.cache.reuse_distance_meters,
        cache_orientation_dot: config.cache.listener_orientation_dot_threshold,
    };
    let (sounds, default_sound) = options.sounds();
    let mut audio = AudioSession::new(
        SoundEngine::new(config)?,
        sounds,
        default_sound,
        options.volume,
    )?;
    let sound_names = audio.sound_names();
    let editable = EditableRoom::new(options.diffraction_radius);
    let mut app = App {
        titles: catalog.iter().map(|entry| entry.title.clone()).collect(),
        catalog,
        room: 0,
        loaded: Loaded {
            description: SceneDescription::default(),
            pairs: Vec::new(),
        },
        triangles: Vec::new(),
        pair: None,
        editable,
        selected: 0,
        acoustics: true,
        show_edges: false,
        panel_open: false,
        status: String::new(),
        listener: ListenerSync::default(),
        last_carry: None,
    };
    let mut camera = looking_at(Vec3::ZERO, Vec3::NEG_X);
    app.select_room(start, &mut audio, &mut camera)?;

    let (mut rl, thread) = raylib::init()
        .size(1280, 720)
        .title("sound-engine sandbox")
        .resizable()
        .msaa_4x()
        .build();
    rl.set_target_fps(60);
    rl.disable_cursor();
    ui::style(&mut rl);
    let mut panel_state = PanelState::default();

    if options.camera_stress.is_some() {
        // Start on the motion path before the first voice's IR is built; a
        // first-frame jump would otherwise rebuild it right after playback.
        camera = looking_at(Vec3::new(7.0, 2.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
        app.sync_listener(&mut audio, &camera, true);
        audio.play(camera::pose(&camera))?;
    }
    let camera_stress = options
        .camera_stress
        .map(|duration| (duration, Instant::now()));
    let mut frame_times = Vec::new();

    while !rl.window_should_close() {
        let frame_started = Instant::now();
        if let Some((duration, started)) = camera_stress {
            if started.elapsed() >= duration {
                break;
            }
            let angle = started.elapsed().as_secs_f32() * 0.75;
            camera.position = Vector3::new(
                angle.cos() * 7.0,
                2.0 + (angle * 0.37).sin(),
                angle.sin() * 4.0,
            );
            camera.target = Vector3::new(0.0, 1.0, 0.0);
        } else if !app.panel_open {
            rl.update_camera(&mut camera, CameraMode::CAMERA_FREE);
        }
        let mut actions = ui::keyboard(&rl, app.panel_open);
        if !app.panel_open && rl.is_key_down(KeyboardKey::KEY_G) {
            app.carry(&mut audio, &camera);
        }
        app.sync_listener(&mut audio, &camera, false);

        let sources = audio.positions();
        let source_sounds = audio.source_sounds();
        let mut d = rl.begin_drawing(&thread);
        d.clear_background(Color::new(18, 22, 26, 255));
        {
            let mut d3 = d.begin_mode3D(camera);
            render::draw_room(&mut d3, &app.triangles);
            if app.show_edges {
                render::draw_edges(&mut d3, &app.loaded.description.diffraction_edges);
            }
            render::draw_sources(&mut d3, &sources, app.selected);
        }
        let pair = app
            .pair
            .map(|index| format!(" | {}", app.loaded.pairs[index].name))
            .unwrap_or_default();
        let title = format!("{}{pair}", app.titles[app.room]);
        let status = format!(
            "{} fuentes | oyente {:.1}, {:.1}, {:.1} | {} FPS | {}",
            sources.len(),
            camera.position.x,
            camera.position.y,
            camera.position.z,
            d.get_fps(),
            app.status
        );
        ui::hud(&mut d, &camera, [&title, &status], &sources, app.panel_open);
        if app.panel_open {
            actions.extend(ui::panel(
                &mut d,
                &app.panel_view(&sources, &source_sounds, &sound_names),
                &mut panel_state,
            ));
        }
        drop(d);

        for action in actions {
            if action == Action::Snapshot {
                let pair = app.pair.map(|index| app.loaded.pairs[index].name.clone());
                let scene = SnapshotScene {
                    room_id: &app.catalog[app.room].id,
                    room_title: &app.titles[app.room],
                    pair: pair.as_deref(),
                    acoustics: app.acoustics,
                    selected: app.selected,
                };
                app.status = match write_snapshot(&mut audio, &scene, &camera, &snapshot_settings) {
                    Ok(folder) => format!("Captura en {}", folder.display()),
                    Err(error) => format!("Error en la captura: {error}"),
                };
                continue;
            }
            if let Err(error) = app.apply(action, &mut audio, &mut camera) {
                app.status = format!("Error: {error}");
            }
            if action == Action::TogglePanel {
                if app.panel_open {
                    rl.enable_cursor();
                } else {
                    rl.disable_cursor();
                }
            }
        }
        if camera_stress.is_some() {
            frame_times.push(frame_started.elapsed().as_secs_f64() * 1000.0);
        }
    }

    audio.engine.stop_sound_player()?;
    drop(audio);
    if let Some(path) = &options.frame_report {
        use std::io::Write;
        let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
        writeln!(file, "frame,total_ms")?;
        for (index, ms) in frame_times.iter().enumerate() {
            writeln!(file, "{index},{ms}")?;
        }
    }
    Ok(())
}
