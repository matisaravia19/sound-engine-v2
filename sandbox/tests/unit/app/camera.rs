use super::*;

#[test]
fn camera_updates_observe_both_time_and_movement_tolerances() {
    let mut sync = ListenerSync::default();
    let now = Instant::now();
    let initial = sync.pending(&camera_at(0.0), now, false).unwrap();
    sync.accepted(initial, now);

    let soon = now + Duration::from_millis(49);
    let later = now + Duration::from_millis(50);
    assert!(sync.pending(&camera_at(0.02), soon, false).is_none());
    assert!(sync.pending(&camera_at(0.02), later, false).is_some());
    assert!(
        sync.pending(&camera_at(0.005), now + Duration::from_secs(1), false)
            .is_none()
    );

    let mut rotated = camera_at(0.0);
    rotated.target = Vector3::new(1.0, 0.0, 0.0);
    assert!(sync.pending(&rotated, later, false).is_some());
}

#[test]
fn unaccepted_updates_remain_pending_and_explicit_jumps_only_bypass_the_interval() {
    let mut sync = ListenerSync::default();
    let now = Instant::now();
    let initial = sync.pending(&camera_at(0.0), now, false).unwrap();
    // No acceptance means the audio update failed and the next frame must retry.
    assert!(sync.pending(&camera_at(0.0), now, false).is_some());
    sync.accepted(initial, now);
    assert!(sync.pending(&camera_at(0.0), now, true).is_none());
    assert!(sync.pending(&camera_at(0.02), now, true).is_some());
    assert!(sync.pending(&camera_at(0.02), now, false).is_none());
}

#[test]
fn the_camera_starts_upright_at_the_listener_facing_the_source() {
    let listener = Vec3::new(1.0, 1.5, 2.0);
    let camera = looking_at(listener, Vec3::new(4.0, 1.5, 6.0));
    let pose = pose(&camera);
    assert_eq!(pose.position, listener);
    assert!((pose.forward - Vec3::new(0.6, 0.0, 0.8)).length() < 1.0e-6);
    assert_eq!(pose.up, Vec3::Y);

    // A source straight overhead still leaves a usable heading.
    let overhead = pose_of(looking_at(listener, listener + Vec3::Y));
    assert!(overhead.forward.cross(overhead.up).length() > 0.5);
}

fn pose_of(camera: Camera3D) -> ListenerPose {
    pose(&camera)
}

fn camera_at(x: f32) -> Camera3D {
    Camera3D::perspective(
        Vector3::new(x, 0.0, 0.0),
        Vector3::new(x, 0.0, -1.0),
        Vector3::new(0.0, 1.0, 0.0),
        60.0,
    )
}
