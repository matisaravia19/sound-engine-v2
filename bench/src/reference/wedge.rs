//! The exact field of a rigid wedge.
//!
//! For a rigid wedge with an infinite edge the exact field is geometric
//! acoustics (the direct sound where the source is visible, one reflection
//! per face where it is valid) plus one first-order edge term. The edge term
//! is integrated over the same finite edge the traced scene has.

use super::Arrival;
use super::btm::{self, EdgePoint};
use crate::scenes::geometry::{quad, scene_from_walls};
use glam::{Vec3, vec3};
use sound_engine::scene::{DiffractionEdge, SceneDescription};
use std::f64::consts::PI;

/// Length in meters of each face, far beyond every case's reflection points.
const FACE_LENGTH: f32 = 80.0;

/// Edge segments of the midpoint rule, converged to 1e-4 at 8 kHz.
const EDGE_SEGMENTS: usize = 65_536;

/// A rigid wedge with its edge on the Y axis from `-half_length` to
/// `half_length`. The air spans `exterior` radians around +X, from the upper
/// face (angle 0, toward +Z) to the lower face (angle `exterior`). A thin
/// screen (`exterior = 2 pi`) is one plane reflecting on both sides.
#[derive(Debug, Clone, Copy)]
pub struct Wedge {
    /// Exterior (air) angle in radians, in `(pi, 2 pi]`.
    pub exterior: f64,
    /// Half the edge length in meters.
    pub half_length: f64,
}

impl Wedge {
    /// Point at angle `theta` from the upper face, distance `radius` from
    /// the edge and height `y`.
    pub fn point(&self, theta: f64, radius: f64, y: f64) -> Vec3 {
        let polar = 0.5 * self.exterior - theta;
        vec3(
            (radius * polar.cos()) as f32,
            y as f32,
            (radius * polar.sin()) as f32,
        )
    }

    /// Cylindrical coordinates of `p` around the edge.
    pub fn edge_point(&self, p: Vec3) -> EdgePoint {
        let (x, z) = (f64::from(p.x), f64::from(p.z));
        EdgePoint {
            theta: (0.5 * self.exterior - z.atan2(x)).rem_euclid(2.0 * PI),
            radius: x.hypot(z),
            z: f64::from(p.y),
        }
    }

    /// The traced scene: rigid faces and the authored edge with strip width
    /// `radius`.
    pub fn scene(&self, radius: f32) -> SceneDescription {
        let half = 0.5 * self.exterior as f32;
        let e = self.half_length as f32;
        let upper = vec3(half.cos(), 0.0, half.sin()) * FACE_LENGTH;
        let lower = vec3(half.cos(), 0.0, -half.sin()) * FACE_LENGTH;
        let mut walls = vec![quad(
            vec3(0.0, -e, 0.0),
            vec3(0.0, e, 0.0),
            vec3(upper.x, e, upper.z),
            vec3(upper.x, -e, upper.z),
        )];
        if self.exterior < 2.0 * PI - 1.0e-6 {
            walls.push(quad(
                vec3(0.0, -e, 0.0),
                vec3(lower.x, -e, lower.z),
                vec3(lower.x, e, lower.z),
                vec3(0.0, e, 0.0),
            ));
        }
        let mut scene = scene_from_walls(walls, 0.0);
        scene.diffraction_edges.push(DiffractionEdge {
            id: 1,
            start: vec3(0.0, -e, 0.0),
            end: vec3(0.0, e, 0.0),
            bisector_dir: Vec3::X,
            edge_angle_radians: self.exterior as f32,
            diffraction_radius: radius,
        });
        scene
    }

    /// Mirror image of `p` across the face at angle `face` (0 or `exterior`).
    fn mirror(&self, p: Vec3, face: f64) -> Vec3 {
        let polar = 0.5 * self.exterior - face;
        let normal = vec3(-(polar.sin() as f32), 0.0, polar.cos() as f32);
        p - 2.0 * p.dot(normal) * normal
    }

    /// Exact arrivals at `receiver` from a unit monopole at `source`.
    pub fn exact(&self, source: Vec3, receiver: Vec3) -> Vec<Arrival> {
        let (s, r) = (self.edge_point(source), self.edge_point(receiver));
        let mut arrivals = Vec::new();
        let mut geometric =
            |from: Vec3| arrivals.push(Arrival::spherical(f64::from(from.distance(receiver))));
        if (s.theta - r.theta).abs() < PI {
            geometric(source);
        }
        if s.theta + r.theta < PI {
            geometric(self.mirror(source, 0.0));
        }
        if s.theta + r.theta > 2.0 * self.exterior - PI {
            geometric(self.mirror(source, self.exterior));
        }
        arrivals.extend(btm::first_order(
            PI / self.exterior,
            s,
            r,
            (-self.half_length, self.half_length),
            EDGE_SEGMENTS,
        ));
        arrivals
    }
}
