use super::*;

/// Whether the open segment `a`-`b` crosses one of the two hanging screens.
fn blocked(case: &Screens, a: DVec3, b: DVec3) -> bool {
    [(0.0, 0.0), (case.spacing, case.top2)]
        .into_iter()
        .any(|(x, top)| {
            let t = (x - a.x) / (b.x - a.x);
            if t <= 1.0e-9 || t >= 1.0 - 1.0e-9 {
                return false;
            }
            let p = a + t * (b - a);
            p.y.abs() <= HALF_LENGTH && p.z <= top && p.z >= top - SCREEN_DEPTH
        })
}

#[test]
fn hanging_screens_leave_only_the_double_edge_path() {
    for case in screens().iter().filter(|case| case.floor.is_none()) {
        let (x1, z1) = case.edge1();
        let (x2, z2) = case.edge2();
        let (s, r) = (case.source, case.receiver);
        assert!(
            blocked(case, s, r),
            "{}: the source sees the receiver",
            case.name
        );
        for y in [-HALF_LENGTH, 0.0, HALF_LENGTH, r.y] {
            let (p1, p2) = (dvec3(x1, y, z1), dvec3(x2, y, z2));
            assert!(
                !blocked(case, s, p1),
                "{}: the source cannot reach edge 1",
                case.name
            );
            assert!(
                blocked(case, s, p2),
                "{}: the source sees edge 2",
                case.name
            );
            assert!(
                blocked(case, p1, r),
                "{}: the receiver sees edge 1",
                case.name
            );
            assert!(
                !blocked(case, p2, r),
                "{}: the receiver cannot reach edge 2",
                case.name
            );
            assert!(
                !blocked(case, p1, p2),
                "{}: the edges do not see each other",
                case.name
            );
        }
    }
}

#[test]
fn the_floor_screen_cuts_every_image_path() {
    for case in screens() {
        let Some(height) = case.floor else { continue };
        let mirror = |p: DVec3| dvec3(p.x, p.y, -p.z);
        for s in [case.source, mirror(case.source)] {
            for r in [case.receiver, mirror(case.receiver)] {
                // The mirrored screen spans -height..height in x = 0.
                let t = -s.x / (r.x - s.x);
                let z = s.z + t * (r.z - s.z);
                assert!(
                    t > 0.0 && t < 1.0 && z.abs() <= height,
                    "{}: an image path avoids the screen",
                    case.name
                );
            }
        }
        assert!(
            case.source.z > 0.0
                && case.receiver.z > 0.0
                && case.source.x < 0.0
                && case.receiver.x > 0.0
        );
    }
}
