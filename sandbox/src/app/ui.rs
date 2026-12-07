//! Controls: the keys of fly mode, the side panel, and the status lines.
//! Both turn input into [`Action`]s, which the app applies after drawing.
use crate::rooms::editable::{EditableRoom, Surface};
use glam::Vec3;
use raylib::consts::{GuiControl, GuiDefaultProperty, GuiListViewProperty};
use raylib::prelude::*;

const PANEL_WIDTH: f32 = 380.0;
const MARGIN: f32 = 12.0;
const ROW: f32 = 23.0;
const TEXT_SIZE: i32 = 15;

/// Something the user asked for.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Action {
    /// Opens or closes the panel, freeing or capturing the cursor.
    TogglePanel,
    /// Loads catalog entry `index`.
    SelectRoom(usize),
    /// Moves to the next (`1`) or previous (`-1`) pair of the room.
    StepPair(i32),
    /// Rebuilds the editable room with these settings.
    EditRoom(EditableRoom),
    /// Adds a source in front of the camera.
    AddSource,
    /// Removes the selected source.
    RemoveSource,
    /// Selects source `index`.
    SelectSource(usize),
    /// Selects the next source.
    NextSource,
    /// Sets the selected source's sound, an index into the offered sounds.
    SetSound(usize),
    /// Plays the selected source's sound.
    PlaySelected,
    /// Stops the selected source.
    StopSelected,
    /// Plays the sound from every source.
    Play,
    /// Stops every voice.
    Stop,
    /// Traces the room, or only distance and direction when off.
    SetAcoustics(bool),
    /// Shows or hides the diffraction edges.
    SetShowEdges(bool),
    /// Writes a debug snapshot.
    Snapshot,
}

/// What the panel shows, read from the app each frame.
pub(super) struct PanelView<'a> {
    /// Titles of the catalog entries.
    pub rooms: &'a [String],
    /// Index of the loaded entry.
    pub room: usize,
    /// The editable room's settings, when it is the loaded room.
    pub editable: Option<EditableRoom>,
    /// Name, index and count of the current pair, when the room has pairs.
    pub pair: Option<(&'a str, usize, usize)>,
    /// Source positions.
    pub sources: &'a [Vec3],
    /// Each source's sound, an index into `sounds`.
    pub source_sounds: &'a [usize],
    /// Names of the offered sounds.
    pub sounds: &'a [String],
    /// Index of the selected source.
    pub selected: usize,
    /// Whether the room is traced.
    pub acoustics: bool,
    /// Whether diffraction edges are drawn.
    pub show_edges: bool,
}

/// Scroll positions and choices the panel keeps between frames.
#[derive(Default)]
pub(super) struct PanelState {
    room_scroll: i32,
    source_scroll: i32,
    /// Index into [`Surface::ALL`] of the surface whose parameters are shown.
    surface: i32,
}

/// Keys available in both modes, and those only flying uses.
pub(super) fn keyboard(rl: &RaylibHandle, panel_open: bool) -> Vec<Action> {
    let mut actions = Vec::new();
    let pressed = |key| rl.is_key_pressed(key);
    if pressed(KeyboardKey::KEY_TAB) {
        actions.push(Action::TogglePanel);
    }
    if pressed(KeyboardKey::KEY_ENTER) {
        actions.push(Action::Play);
    }
    if pressed(KeyboardKey::KEY_BACKSPACE) {
        actions.push(Action::Stop);
    }
    if !panel_open {
        for (key, action) in [
            (KeyboardKey::KEY_N, Action::AddSource),
            (KeyboardKey::KEY_F, Action::NextSource),
            (KeyboardKey::KEY_R, Action::PlaySelected),
            (KeyboardKey::KEY_DELETE, Action::RemoveSource),
            (KeyboardKey::KEY_PAGE_UP, Action::StepPair(-1)),
            (KeyboardKey::KEY_PAGE_DOWN, Action::StepPair(1)),
            (KeyboardKey::KEY_P, Action::Snapshot),
        ] {
            if pressed(key) {
                actions.push(action);
            }
        }
    }
    actions
}

/// Sets the panel's text size; call once after the window opens.
pub(super) fn style(rl: &mut RaylibHandle) {
    rl.gui_set_style(
        GuiControl::DEFAULT,
        GuiDefaultProperty::TEXT_SIZE,
        TEXT_SIZE,
    );
    rl.gui_set_style(
        GuiControl::LISTVIEW,
        GuiListViewProperty::LIST_ITEMS_HEIGHT,
        ROW as i32 - 4,
    );
}

/// Draws the panel on the right and returns what its controls asked for.
pub(super) fn panel(
    d: &mut RaylibDrawHandle,
    view: &PanelView,
    state: &mut PanelState,
) -> Vec<Action> {
    let mut actions = Vec::new();
    let x = d.get_screen_width() as f32 - PANEL_WIDTH;
    let width = PANEL_WIDTH - 2.0 * MARGIN;
    let height = d.get_screen_height() as f32;
    d.draw_rectangle_rec(
        Rectangle::new(x, 0.0, PANEL_WIDTH, height),
        Color::new(24, 30, 36, 240),
    );
    let mut y = MARGIN;
    let mut row = |rows: f32| {
        let bounds = Rectangle::new(x + MARGIN, y, width, rows * ROW - 4.0);
        y += rows * ROW;
        bounds
    };
    let half = |bounds: Rectangle, right: bool| Rectangle {
        x: bounds.x
            + if right {
                bounds.width / 2.0 + 2.0
            } else {
                0.0
            },
        width: bounds.width / 2.0 - 2.0,
        ..bounds
    };

    d.gui_label(row(1.0), "Room");
    let mut active = view.room as i32;
    let mut focus = -1;
    // The extended list takes any number of items; the `;`-joined one
    // stops at raygui's split limit.
    // raygui reports the choice through `active`; -1 means none. The
    // binding names its arguments (focus, scroll, active) but forwards them
    // in that order to C's (scroll, active, focus), so they are passed here
    // in C's order; otherwise hovering an item would select it.
    d.gui_list_view_ex(
        row(7.0),
        view.rooms.iter(),
        &mut state.room_scroll,
        &mut active,
        &mut focus,
    );
    if active >= 0 && active as usize != view.room {
        actions.push(Action::SelectRoom(active as usize));
    }

    if let Some((name, index, count)) = view.pair {
        d.gui_label(row(1.0), &format!("Position {}/{count}: {name}", index + 1));
        let buttons = row(1.0);
        if d.gui_button(half(buttons, false), "< Previous") {
            actions.push(Action::StepPair(-1));
        }
        if d.gui_button(half(buttons, true), "Next >") {
            actions.push(Action::StepPair(1));
        }
    }

    d.gui_label(row(1.0), "Sources");
    let labels: Vec<String> = view
        .sources
        .iter()
        .enumerate()
        .zip(view.source_sounds)
        .map(|((i, p), &sound)| {
            format!(
                "{}: {} ({:.1}, {:.1}, {:.1})",
                i + 1,
                view.sounds[sound],
                p.x,
                p.y,
                p.z
            )
        })
        .collect();
    let mut active = view.selected as i32;
    d.gui_list_view(
        row(2.0),
        &labels.join(";"),
        &mut state.source_scroll,
        &mut active,
    );
    if active >= 0 && active as usize != view.selected {
        actions.push(Action::SelectSource(active as usize));
    }
    let buttons = row(1.0);
    if d.gui_button(half(buttons, false), "Add") {
        actions.push(Action::AddSource);
    }
    if d.gui_button(half(buttons, true), "Remove") {
        actions.push(Action::RemoveSource);
    }
    if let Some(&sound) = view.source_sounds.get(view.selected) {
        let bounds = row(1.0);
        d.gui_label(
            Rectangle {
                width: 80.0,
                ..bounds
            },
            "Sound",
        );
        let mut choice = sound as i32;
        d.gui_combo_box(
            Rectangle {
                x: bounds.x + 84.0,
                width: bounds.width - 84.0,
                ..bounds
            },
            &view.sounds.join(";"),
            &mut choice,
        );
        if choice as usize != sound {
            actions.push(Action::SetSound(choice as usize));
        }
        let buttons = row(1.0);
        if d.gui_button(half(buttons, false), "Play this one") {
            actions.push(Action::PlaySelected);
        }
        if d.gui_button(half(buttons, true), "Stop this one") {
            actions.push(Action::StopSelected);
        }
    }

    d.gui_label(row(1.0), "Audio and view");
    for (label, value, action) in [
        (
            "Room acoustics",
            view.acoustics,
            Action::SetAcoustics as fn(bool) -> Action,
        ),
        ("Show edges", view.show_edges, Action::SetShowEdges),
    ] {
        let mut bounds = row(1.0);
        bounds.width = bounds.height;
        let mut checked = value;
        d.gui_check_box(bounds, label, &mut checked);
        if checked != value {
            actions.push(action(checked));
        }
    }
    let buttons = row(1.0);
    if d.gui_button(half(buttons, false), "Play all") {
        actions.push(Action::Play);
    }
    if d.gui_button(half(buttons, true), "Stop all") {
        actions.push(Action::Stop);
    }

    if let Some(room) = view.editable {
        d.gui_label(row(1.0), "Editable room");
        let mut edited = room;
        for (label, value) in [
            ("Ceiling", &mut edited.ceiling),
            ("Outer walls", &mut edited.walls),
            ("Divider", &mut edited.divider),
            ("Door closed", &mut edited.door_closed),
            ("Diffraction at the door", &mut edited.diffraction),
        ] {
            let mut bounds = row(1.0);
            bounds.width = bounds.height;
            d.gui_check_box(bounds, label, value);
        }
        let bounds = row(1.0);
        d.gui_label(
            Rectangle {
                width: 80.0,
                ..bounds
            },
            "Surface",
        );
        let labels: Vec<&str> = Surface::ALL.iter().map(|surface| surface.label()).collect();
        d.gui_combo_box(
            Rectangle {
                x: bounds.x + 84.0,
                width: bounds.width - 84.0,
                ..bounds
            },
            &labels.join(";"),
            &mut state.surface,
        );
        let surface = &mut edited.materials[state.surface as usize];
        // Transmission counts as absorbed, so its slider stops at the
        // absorption.
        let absorption = surface.absorption;
        for (label, value, min, max, unit) in [
            ("Absorption", &mut surface.absorption, 0.0, 1.0, ""),
            (
                "Transmission",
                &mut surface.transmission,
                0.0,
                absorption,
                "",
            ),
            ("Scattering", &mut surface.scattering, 0.0, 1.0, ""),
            (
                "Refl. phase",
                &mut surface.reflection_phase,
                -180.0,
                180.0,
                " deg",
            ),
            (
                "Trans. phase",
                &mut surface.transmission_phase,
                -180.0,
                180.0,
                " deg",
            ),
        ] {
            let bounds = row(1.0);
            d.gui_label(
                Rectangle {
                    width: 110.0,
                    ..bounds
                },
                label,
            );
            let precision = if unit.is_empty() {
                2
            } else {
                0
            };
            d.gui_slider_bar(
                Rectangle {
                    x: bounds.x + 114.0,
                    width: bounds.width - 114.0 - 64.0,
                    ..bounds
                },
                "",
                &format!("{value:.precision$}{unit}"),
                value,
                min,
                max,
            );
        }
        surface.transmission = surface.transmission.min(surface.absorption);
        if edited != room {
            actions.push(Action::EditRoom(edited));
        }
    }

    actions
}

/// Draws the room and status lines, the key help, and each source's number.
pub(super) fn hud(
    d: &mut RaylibDrawHandle,
    camera: &Camera3D,
    lines: [&str; 2],
    sources: &[Vec3],
    panel_open: bool,
) {
    for (index, &source) in sources.iter().enumerate() {
        let at = d.get_world_to_screen(super::camera::vector(source + Vec3::Y * 0.3), *camera);
        d.draw_text(
            &(index + 1).to_string(),
            at.x as i32,
            at.y as i32,
            20,
            Color::RAYWHITE,
        );
    }
    let help = if panel_open {
        "Tab: fly again | Enter: play all | Backspace: stop all"
    } else {
        "WASD, mouse, Space/Ctrl: move | Tab: panel | Enter: play all | Backspace: stop all\n\
         N: new source | F: next source | R: play the selected one | G (hold): carry the source\n\
         Delete: remove | PageUp/PageDown: position | P: snapshot"
    };
    d.draw_rectangle(8, 8, 900, 118, Color::new(12, 16, 20, 200));
    d.draw_text(lines[0], 16, 16, 20, Color::RAYWHITE);
    d.draw_text(lines[1], 16, 42, 18, Color::LIGHTGRAY);
    d.draw_text(help, 16, 68, 14, Color::GRAY);
}
