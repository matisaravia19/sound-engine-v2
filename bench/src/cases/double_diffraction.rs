//! Double diffraction, against the second-order BTM integral.
//!
//! Two parallel thin rigid screens with edges along Y: the source sees only
//! the first edge and the receiver only the second, so the only path is
//! source, edge 1, edge 2, receiver. The reference is
//!
//!   H(f) = nu1 nu2 / (16 pi^2) * integral of
//!          beta1 * beta2 / (m n l) * exp(-j k (m + n + l)) dz1 dz2
//!
//! with m, n, l the three legs, beta1 the directivity of edge 1 between the
//! source and edge 2 and beta2 that of edge 2 between edge 1 and the
//! receiver. Reflections between the screens are not part of it.
//!
//! A second family puts one screen on a rigid floor, so sound bends and then
//! reflects: the reference is the four first-order edge terms of the source,
//! the receiver and their floor images. It neglects the double diffraction
//! across the mirrored screen, `2h` away, so it is close but not exact.
//!
//! The engine does not model double diffraction accurately yet, so these
//! cases only report their errors.

use super::LevelsCase;
use crate::analysis::Bands;
use crate::case::{Case, Trace};
use crate::reference::btm::{self, EdgeIntegral, EdgePoint, Resolution};
use crate::scenes::geometry::{quad_x, quad_z, scene_from_walls};
use glam::{DVec3, Vec3, dvec3, vec3};
use sound_engine::scene::{DiffractionEdge, SceneDescription};
use std::f64::consts::PI;

/// Edge half length in meters.
const HALF_LENGTH: f64 = 30.0;
/// Depth of the hanging screens in meters.
const SCREEN_DEPTH: f64 = 30.0;
/// Height of the screen on the floor in meters.
const FLOOR_SCREEN_HEIGHT: f64 = 3.0;
/// Thin screens: wedge index `pi / (2 pi)`.
const NU: f64 = 0.5;
/// Strip width of the edges unless the settings override it.
const RADIUS: f32 = 1.25;

/// Two screens in the planes `x = 0` (edge at `z = 0`) and `x = spacing`
/// (edge at `z = top2`), both hanging `SCREEN_DEPTH` down; or, with
/// `floor`, one screen in `x = 0` from the rigid floor `z = 0` up to its edge
/// at `z = floor`.
#[derive(Debug, Clone, Copy)]
struct Screens {
    name: &'static str,
    floor: Option<f64>,
    spacing: f64,
    top2: f64,
    source: DVec3,
    receiver: DVec3,
}

impl Screens {
    fn edge1(&self) -> (f64, f64) {
        (0.0, 0.0)
    }

    fn edge2(&self) -> (f64, f64) {
        (self.spacing, self.top2)
    }

    fn scene(&self) -> SceneDescription {
        let e = HALF_LENGTH as f32;
        let edge = |id, x: f64, z: f64| DiffractionEdge {
            id,
            start: vec3(x as f32, -e, z as f32),
            end: vec3(x as f32, e, z as f32),
            bisector_dir: Vec3::Z,
            edge_angle_radians: (2.0 * PI) as f32,
            diffraction_radius: RADIUS,
        };
        if let Some(height) = self.floor {
            let walls = vec![
                quad_x(0.0, -e, e, 0.0, height as f32),
                quad_z(0.0, -100.0, 100.0, -100.0, 100.0),
            ];
            let mut scene = scene_from_walls(walls, 0.0);
            scene.diffraction_edges.push(edge(1, 0.0, height));
            return scene;
        }
        let depth = SCREEN_DEPTH as f32;
        let walls = vec![
            quad_x(0.0, -e, e, -depth, 0.0),
            quad_x(self.spacing as f32, -e, e, -depth, self.top2 as f32),
        ];
        let mut scene = scene_from_walls(walls, 0.0);
        for (id, (x, z)) in [(1, self.edge1()), (2, self.edge2())] {
            scene.diffraction_edges.push(edge(id, x, z));
        }
        scene
    }

    /// The reference as edge integrals that add coherently.
    fn integrals(&self) -> Vec<EdgeIntegral<'_>> {
        match self.floor {
            Some(height) => self.floor_integrals(height),
            None => vec![self.double_integral()],
        }
    }

    /// The four first-order terms of the top edge at `height` for (S, R),
    /// (S', R), (S, R') and (S', R'), with ' the image in the floor.
    fn floor_integrals(&self, height: f64) -> Vec<EdgeIntegral<'static>> {
        let mirror = |p: DVec3| dvec3(p.x, p.y, -p.z);
        let edge = (0.0, height);
        let mut integrals = Vec::new();
        for source in [self.source, mirror(self.source)] {
            for receiver in [self.receiver, mirror(self.receiver)] {
                integrals.push(btm::first_order_integral(
                    NU,
                    polar(edge, source),
                    polar(edge, receiver),
                ));
            }
        }
        integrals
    }

    /// Source, edge 1, edge 2, receiver.
    fn double_integral(&self) -> EdgeIntegral<'_> {
        let (s, r) = (self.source, self.receiver);
        let (e1, e2) = (self.edge1(), self.edge2());
        let source = polar(e1, s);
        let edge2_from_1 = polar(e1, dvec3(e2.0, 0.0, e2.1));
        let edge1_from_2 = polar(e2, dvec3(e1.0, 0.0, e1.1));
        let receiver = polar(e2, r);
        // In the unfolded picture the path is straight: the stationary edge
        // points split the travel along Y in proportion to the legs.
        let total = source.radius + edge2_from_1.radius + receiver.radius;
        let centers = (
            s.y + (r.y - s.y) * source.radius / total,
            s.y + (r.y - s.y) * (source.radius + edge2_from_1.radius) / total,
        );
        let scale = NU * NU / (16.0 * PI * PI);
        EdgeIntegral {
            centers,
            second_axis: true,
            at: Box::new(move |z1, z2| {
                let p1 = dvec3(e1.0, z1, e1.1);
                let p2 = dvec3(e2.0, z2, e2.1);
                let (m, n, l) = (s.distance(p1), p1.distance(p2), p2.distance(r));
                let x1 = (m * n + (z1 - s.y) * (z1 - z2)) / (source.radius * edge2_from_1.radius);
                let x2 = (n * l + (z2 - z1) * (z2 - r.y)) / (edge1_from_2.radius * receiver.radius);
                let weight = scale
                    * btm::beta(NU, source.theta, edge2_from_1.theta, x1)
                    * btm::beta(NU, edge1_from_2.theta, receiver.theta, x2)
                    / (m * n * l);
                (m + n + l, weight)
            }),
        }
    }

    fn into_case(self) -> Case {
        LevelsCase {
            name: format!("screens-{}", self.name),
            group: "double-diffraction",
            trace: Trace::new(self.scene(), 4, 0.25),
            source: self.source.as_vec3(),
            listener: self.receiver.as_vec3(),
            exact: Box::new(move |bands: &Bands| {
                btm::integral_levels(
                    &self.integrals(),
                    (-HALF_LENGTH, HALF_LENGTH),
                    Resolution::DEFAULT,
                    bands,
                )
            }),
            tolerance_db: None,
            peak_delay: None,
        }
        .into_case()
    }
}

/// Cylindrical coordinates around a screen edge at `(x, z)` whose face
/// hangs toward -Z: the angle from that face through the air, as the
/// engine measures it for bisector +Z and edge direction +Y.
fn polar((x, z): (f64, f64), p: DVec3) -> EdgePoint {
    let (dx, dz) = (p.x - x, p.z - z);
    EdgePoint {
        theta: dx.atan2(dz) + PI,
        radius: dx.hypot(dz),
        z: p.y,
    }
}

fn screens() -> Vec<Screens> {
    let base = |name, spacing: f64| Screens {
        name,
        floor: None,
        spacing,
        top2: 0.0,
        source: dvec3(-2.0, 0.0, -1.0),
        receiver: dvec3(spacing + 2.0, 0.0, -1.0),
    };
    let mut oblique = base("oblique", 1.0);
    oblique.receiver.y = 3.0;
    // The receiver 1.5 degrees below the line from edge 1 to edge 2.
    let mut grazing = base("grazing", 1.0);
    grazing.top2 = -0.5;
    grazing.receiver.z = grazing.top2 + 2.0 * ((-0.5_f64).atan2(1.0) - 1.5_f64.to_radians()).tan();
    let mut deep = base("deep", 1.0);
    deep.source.z = -4.0;
    deep.receiver.z = -4.0;
    let floor = |name, source: DVec3, receiver: DVec3| Screens {
        name,
        floor: Some(FLOOR_SCREEN_HEIGHT),
        spacing: 0.0,
        top2: 0.0,
        source,
        receiver,
    };
    vec![
        base("equal", 1.0),
        base("thick-0.25", 0.25),
        base("far-5", 5.0),
        oblique,
        grazing,
        deep,
        floor("floor-a", dvec3(-2.0, 0.0, 0.5), dvec3(2.0, 0.0, 0.5)),
        floor(
            "floor-low-source",
            dvec3(-2.0, 0.0, 0.05),
            dvec3(2.0, 0.0, 1.5),
        ),
        floor("floor-far", dvec3(-2.0, 0.0, 0.5), dvec3(6.0, 0.0, 0.5)),
        floor("floor-oblique", dvec3(-2.0, 0.0, 0.5), dvec3(2.0, 3.0, 0.5)),
    ]
}

pub(super) fn cases() -> Vec<Case> {
    screens().into_iter().map(Screens::into_case).collect()
}

#[cfg(test)]
#[path = "../../tests/unit/cases/double_diffraction.rs"]
mod tests;
