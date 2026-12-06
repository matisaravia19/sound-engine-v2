//! The camera is the listener: its pose, where it starts, and how often its
//! moves reach the engine.
use glam::Vec3;
use raylib::prelude::{Camera3D, Vector3};
use sound_engine::ListenerPose;
use std::time::{Duration, Instant};

const UPDATE_INTERVAL: Duration = Duration::from_millis(50);
const POSITION_EPSILON_METERS: f32 = 0.01;
const ORIENTATION_DOT_THRESHOLD: f32 = 0.999_96;
const FIELD_OF_VIEW_DEGREES: f32 = 60.0;

/// A camera at `listener`, looking at `target`, upright.
pub(super) fn looking_at(listener: Vec3, target: Vec3) -> Camera3D {
    // A target straight above or below would leave no horizontal heading.
    let target = if (target - listener).cross(Vec3::Y).length_squared() < 1.0e-6 {
        listener + Vec3::NEG_X
    } else {
        target
    };
    Camera3D::perspective(
        vector(listener),
        vector(target),
        Vector3::new(0.0, 1.0, 0.0),
        FIELD_OF_VIEW_DEGREES,
    )
}

/// The listener pose of `camera`.
pub(super) fn pose(camera: &Camera3D) -> ListenerPose {
    ListenerPose {
        position: point(camera.position),
        forward: (point(camera.target) - point(camera.position)).normalize_or_zero(),
        up: point(camera.up).normalize_or_zero(),
    }
}

/// Converts display coordinates to engine coordinates; both use the same axes.
pub(super) fn point(value: Vector3) -> Vec3 {
    Vec3::new(value.x, value.y, value.z)
}

/// Converts engine coordinates to display coordinates.
pub(super) fn vector(value: Vec3) -> Vector3 {
    Vector3::new(value.x, value.y, value.z)
}

/// Coalesces camera moves into listener updates: at most one per interval,
/// and none while the camera barely moves.
#[derive(Default)]
pub(super) struct ListenerSync {
    last: Option<(ListenerPose, Instant)>,
}

impl ListenerSync {
    /// The camera's pose when it should reach the engine; `immediate`
    /// skips the interval, for jumps the user asked for. A pose stays
    /// pending until [`Self::accepted`] records it.
    pub(super) fn pending(
        &self,
        camera: &Camera3D,
        now: Instant,
        immediate: bool,
    ) -> Option<ListenerPose> {
        let current = pose(camera);
        match self.last {
            Some((_, at)) if !immediate && now.duration_since(at) < UPDATE_INTERVAL => None,
            Some((last, _)) if poses_match(last, current) => None,
            _ => Some(current),
        }
    }

    /// Records a pose the engine accepted at `now`.
    pub(super) fn accepted(&mut self, pose: ListenerPose, now: Instant) {
        self.last = Some((pose, now));
    }
}

fn poses_match(left: ListenerPose, right: ListenerPose) -> bool {
    left.position.distance_squared(right.position) <= POSITION_EPSILON_METERS.powi(2)
        && left.forward.dot(right.forward) >= ORIENTATION_DOT_THRESHOLD
        && left.up.dot(right.up) >= ORIENTATION_DOT_THRESHOLD
}

#[cfg(test)]
#[path = "../../tests/unit/app/camera.rs"]
mod tests;
