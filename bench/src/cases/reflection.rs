//! Specular reflection, transmission and rooms, against image sources.

use super::LevelsCase;
use crate::case::{Case, Trace};
use crate::reference::geometric::Surface;
use crate::reference::{
    Arrival, Complex, SPEED_OF_SOUND, images, reflection_gain, transmission_gain,
};
use crate::scenes::geometry::{quad_x, scene_from_walls, shoebox_scene};
use glam::{Mat4, Vec3, vec3};
use sound_engine::scene::{BAND_COUNT, Complex as EngineComplex, SceneDescription};
use std::f32::consts::FRAC_PI_2;

/// Plane cases: a few image paths, each sampled by many rays.
const PLANE_TOLERANCE_DB: f64 = 0.5;
/// Room cases: hundreds of interfering images; the 62.5 Hz band is off by
/// about 1 dB.
const ROOM_TOLERANCE_DB: f64 = 1.5;
/// The slab passes little at 8 kHz, where its band picks up about 1 dB
/// from its louder neighbour during synthesis.
const TRANSMISSION_TOLERANCE_DB: f64 = 1.5;
/// Random-incidence absorption of the absorbing rooms' walls.
const ROOM_ABSORPTION: f32 = 0.36;

pub(super) fn cases() -> Vec<Case> {
    let (source, listener) = (vec3(1.1, -0.3, 0.2), vec3(2.7, 0.8, -0.4));
    let mut cases = vec![
        plane("rigid-plane", source, listener, Surface::rigid()),
        plane("rigid-plane-reversed", listener, source, Surface::rigid()),
        plane(
            "absorbing-plane",
            source,
            listener,
            Surface::from_absorption([ROOM_ABSORPTION; BAND_COUNT]),
        ),
        plane(
            "plane-band-absorption",
            source,
            listener,
            Surface::from_absorption([0.05, 0.1, 0.2, 0.4, 0.6, 0.75, 0.9, 0.95]),
        ),
        plane(
            "plane-complex-admittance",
            source,
            listener,
            // Changes smoothly from band to band: band synthesis blends
            // neighbouring bands, which octave levels would pick up from
            // sharp phase jumps (the arrivals group checks those per band).
            Surface::opaque([
                EngineComplex::new(0.02, 0.3),
                EngineComplex::new(0.04, 0.25),
                EngineComplex::new(0.08, 0.18),
                EngineComplex::new(0.15, 0.1),
                EngineComplex::new(0.25, 0.0),
                EngineComplex::new(0.4, -0.1),
                EngineComplex::new(0.6, -0.2),
                EngineComplex::new(0.9, -0.3),
            ]),
        ),
        // A very soft surface reflects with the pressure inverted.
        plane(
            "plane-inverted-phase",
            source,
            listener,
            Surface::opaque([EngineComplex::real(1.0e4); BAND_COUNT]),
        ),
        transmission(),
    ];
    for (name, rotation) in [
        ("parallel-planes", Mat4::IDENTITY),
        (
            "parallel-planes-rotated-z",
            Mat4::from_rotation_z(FRAC_PI_2),
        ),
        (
            "parallel-planes-rotated-y",
            Mat4::from_rotation_y(FRAC_PI_2),
        ),
    ] {
        cases.push(parallel_planes(name, rotation));
    }
    cases.extend(rooms());
    cases
}

/// One infinite-looking plane at `x = 0` of the given surface: the image
/// takes its reflection at the angle the image path meets the plane.
fn plane(name: &str, source: Vec3, listener: Vec3, surface: Surface) -> Case {
    let mut scene = scene_from_walls(vec![quad_x(0.0, -80.0, 80.0, -80.0, 80.0)], 0.0);
    scene.materials[0] = surface.material(1);
    let image = vec3(-source.x, source.y, source.z);
    let direct = f64::from(source.distance(listener));
    let reflected = f64::from(image.distance(listener));
    let cos = f64::from(listener.x - image.x) / reflected;
    let gain = reflection_gain(&surface, cos);
    LevelsCase {
        name: name.into(),
        group: "reflection",
        trace: Trace::new(scene, 1, 0.05),
        source,
        listener,
        exact: Box::new(move |bands| {
            bands.exact(&[
                Arrival::spherical(direct),
                Arrival::spherical(reflected).times(gain),
            ])
        }),
        tolerance_db: Some(PLANE_TOLERANCE_DB),
        peak_delay: Some(direct / SPEED_OF_SOUND),
    }
    .into_case()
}

/// A closed slab between source and listener that reflects nothing at
/// normal incidence: the only path is the direct one, scaled by the
/// transmission of each band at the angle it crosses the slab.
fn transmission() -> Case {
    let transmitted: [f64; BAND_COUNT] = [0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02];
    let phase: [f64; BAND_COUNT] = [-0.2, -0.4, -0.6, -0.8, -1.0, -1.2, -1.4, -1.5];
    let surface = Surface::matched_panel(std::array::from_fn(|band| {
        Complex::from_polar(transmitted[band].sqrt(), phase[band])
    }));
    let mut scene = solid_box(vec3(-0.05, -40.0, -40.0), vec3(0.05, 40.0, 40.0));
    scene.materials[0] = surface.material(1);
    let (source, listener) = (vec3(-2.0, 0.3, 0.1), vec3(3.0, -0.2, 0.4));
    let direct = f64::from(source.distance(listener));
    let cos = f64::from(listener.x - source.x) / direct;
    let gain = transmission_gain(&surface, cos);
    LevelsCase {
        name: "transmission-slab".into(),
        group: "reflection",
        trace: Trace::new(scene, 2, 0.05),
        source,
        listener,
        exact: Box::new(move |bands| bands.exact(&[Arrival::spherical(direct).times(gain)])),
        tolerance_db: Some(TRANSMISSION_TOLERANCE_DB),
        // The phase falls with frequency, a real group delay: the peak moves.
        peak_delay: None,
    }
    .into_case()
}

/// Two parallel planes 10 m apart, up to six reflections. Rotating the whole
/// scene keeps every path but changes how the rays meet it.
fn parallel_planes(name: &str, rotation: Mat4) -> Case {
    const LENGTH: f32 = 10.0;
    const ORDER: u32 = 6;
    let (source, listener) = (vec3(2.1, -0.4, 0.3), vec3(7.3, 0.6, -0.2));
    let mut scene = scene_from_walls(
        vec![
            quad_x(0.0, -80.0, 80.0, -80.0, 80.0),
            quad_x(LENGTH, -80.0, 80.0, -80.0, 80.0),
        ],
        ROOM_ABSORPTION,
    );
    scene.objects[0].transform = rotation;
    let surface = Surface::from_absorption([ROOM_ABSORPTION; BAND_COUNT]);
    LevelsCase {
        name: name.into(),
        group: "reflection",
        trace: Trace::new(scene, ORDER, 0.3),
        source: rotation.transform_point3(source),
        listener: rotation.transform_point3(listener),
        exact: Box::new(move |bands| {
            bands.exact(&images::parallel_planes(
                f64::from(LENGTH),
                source,
                listener,
                ORDER,
                &|cos| reflection_gain(&surface, cos),
            ))
        }),
        tolerance_db: Some(ROOM_TOLERANCE_DB),
        peak_delay: None,
    }
    .into_case()
}

/// A 10 x 8 x 6 m box: absorbing walls up to sixth order, and rigid walls
/// with every image that arrives inside the response.
fn rooms() -> [Case; 2] {
    let size = vec3(10.0, 8.0, 6.0);
    let (source, listener) = (vec3(2.1, 2.7, 2.2), vec3(7.4, 5.9, 3.8));
    let seconds = 16_384.0 / 48_000.0;
    let surface = Surface::from_absorption([ROOM_ABSORPTION; BAND_COUNT]);
    let absorbing = LevelsCase {
        name: "absorbing-room".into(),
        group: "reflection",
        trace: Trace::new(shoebox_scene(size, ROOM_ABSORPTION), 6, seconds),
        source,
        listener,
        exact: Box::new(move |bands| {
            bands.exact(&images::shoebox(size, source, listener, 6, &|cos| {
                reflection_gain(&surface, cos)
            }))
        }),
        tolerance_db: Some(ROOM_TOLERANCE_DB),
        peak_delay: None,
    };
    // Thirty reflections reach every image inside the response window.
    let max_length = seconds * SPEED_OF_SOUND;
    let rigid = LevelsCase {
        name: "rigid-room".into(),
        group: "reflection",
        trace: Trace::new(shoebox_scene(size, 0.0), 30, seconds),
        source,
        listener,
        exact: Box::new(move |bands| {
            bands.exact(&images::rigid_shoebox_within(
                size, source, listener, max_length,
            ))
        }),
        tolerance_db: Some(ROOM_TOLERANCE_DB),
        peak_delay: None,
    };
    [absorbing.into_case(), rigid.into_case()]
}

/// A closed axis-aligned box whose triangles wind counter-clockwise seen
/// from outside, as transmissive objects require.
fn solid_box(min: Vec3, max: Vec3) -> SceneDescription {
    let corner = |i: usize| {
        vec3(
            if i & 1 == 0 {
                min.x
            } else {
                max.x
            },
            if i & 2 == 0 {
                min.y
            } else {
                max.y
            },
            if i & 4 == 0 {
                min.z
            } else {
                max.z
            },
        )
    };
    let faces = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    let walls = faces
        .iter()
        .map(|&[a, b, c, d]| {
            vec![
                corner(a),
                corner(b),
                corner(c),
                corner(a),
                corner(c),
                corner(d),
            ]
        })
        .collect();
    scene_from_walls(walls, 0.0)
}
