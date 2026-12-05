//! Biot-Tolstoy-Medwin edge diffraction of rigid wedges.
//!
//! The edge integral is the exact diffracted field of an infinite rigid
//! wedge; integrating it over a finite edge gives the standard finite-edge
//! reference of geometric acoustics. Positions are in the edge's cylindrical
//! coordinates: the angle from one face measured through the air, the
//! distance to the edge line and the coordinate along it.

use super::{Arrival, Complex, SPEED_OF_SOUND, UNITY};
use crate::analysis::Bands;
use sound_engine::scene::BAND_COUNT;
use std::f64::consts::PI;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A point in an edge's cylindrical coordinates.
#[derive(Debug, Clone, Copy)]
pub struct EdgePoint {
    /// Angle in radians from the reference face, through the air.
    pub theta: f64,
    /// Distance to the edge line in meters.
    pub radius: f64,
    /// Coordinate along the edge in meters.
    pub z: f64,
}

/// BTM directivity of an edge element between end angles `ta` and `tb`, for
/// a wedge index `nu = pi / exterior angle` and `x = cosh(eta)` of the
/// element.
pub fn beta(nu: f64, ta: f64, tb: f64, x: f64) -> f64 {
    let c = (nu * x.max(1.0).acosh()).cosh();
    let mut sum = 0.0;
    for a in [-1.0, 1.0] {
        for b in [-1.0, 1.0] {
            let phi = nu * (PI + a * ta + b * tb);
            sum += phi.sin() / (c - phi.cos());
        }
    }
    sum
}

/// `cosh(eta)` of the element at `z` between `a` and `b`, and the two leg
/// lengths.
fn element(a: EdgePoint, b: EdgePoint, z: f64) -> (f64, f64, f64) {
    let (za, zb) = (z - a.z, z - b.z);
    let m = a.radius.hypot(za);
    let l = b.radius.hypot(zb);
    ((m * l + za * zb) / (a.radius * b.radius), m, l)
}

/// First-order edge term from `source` to `receiver` over the edge
/// `[start, end]`, as `segments` midpoint arrivals. The midpoint rule never
/// evaluates the integrable singularity at the shortest path.
pub fn first_order(
    nu: f64,
    source: EdgePoint,
    receiver: EdgePoint,
    (start, end): (f64, f64),
    segments: usize,
) -> Vec<Arrival> {
    let step = (end - start) / segments as f64;
    (0..segments)
        .map(|segment| {
            let z = start + (segment as f64 + 0.5) * step;
            let (x, m, l) = element(source, receiver, z);
            Arrival {
                length: m + l,
                pressure: -nu / (4.0 * PI) * beta(nu, source.theta, receiver.theta, x) * step
                    / (m * l),
                gain: UNITY,
            }
        })
        .collect()
}

/// An edge integral over one or two edge coordinates, for orders the
/// arrival list cannot hold: `at(z1, z2)` gives the path length and weight
/// (without grid widths) and `centers` the stationary coordinates where the
/// grids concentrate. A first-order integral ignores `z2`.
pub struct EdgeIntegral<'a> {
    /// Stationary coordinate on each edge.
    pub centers: (f64, f64),
    /// Whether the integral runs over a second edge.
    pub second_axis: bool,
    /// Path length and weight of the element pair at `(z1, z2)`.
    pub at: Box<dyn Fn(f64, f64) -> (f64, f64) + Sync + 'a>,
}

/// The first-order edge term as an [`EdgeIntegral`], to check the second-order
/// quadrature against [`first_order`].
pub fn first_order_integral(nu: f64, a: EdgePoint, b: EdgePoint) -> EdgeIntegral<'static> {
    EdgeIntegral {
        centers: (a.z + (b.z - a.z) * a.radius / (a.radius + b.radius), 0.0),
        second_axis: false,
        at: Box::new(move |z, _| {
            let (x, m, l) = element(a, b, z);
            (
                m + l,
                -nu / (4.0 * PI) * beta(nu, a.theta, b.theta, x) / (m * l),
            )
        }),
    }
}

/// Density of the adaptive quadrature grid.
#[derive(Debug, Clone, Copy)]
pub struct Resolution {
    /// Step per meter of distance from the stationary point, near it.
    pub ds: f64,
    /// Largest phase advance in radians per node at the band's top frequency.
    pub phase_step: f64,
}

impl Resolution {
    /// The grid that converged to 0.01 dB on every double-diffraction case.
    pub const DEFAULT: Self = Self {
        ds: 0.02,
        phase_step: 2.0,
    };

    /// A grid `factor` times denser.
    pub fn refined(self, factor: f64) -> Self {
        Self {
            ds: self.ds / factor,
            phase_step: self.phase_step / factor,
        }
    }

    /// Midpoint nodes (position, width) on `edge`. The step grows like
    /// `ds * sqrt(0.05^2 + u^2)` with the distance `u` to `center`, dense
    /// where the field builds up, and is capped so the phase of the top
    /// frequency never advances more than `phase_step` per node, which keeps
    /// the far edge from aliasing.
    fn grid(self, (start, end): (f64, f64), center: f64, k_top: f64) -> Vec<(f64, f64)> {
        let step = |u: f64| (self.ds * 0.05_f64.hypot(u)).min(self.phase_step / k_top);
        let mut nodes = Vec::new();
        let mut position = start;
        while position < end {
            let width = step(position + 0.5 * step(position - center) - center).min(end - position);
            nodes.push((position + 0.5 * width, width));
            position += width;
        }
        nodes
    }
}

/// Octave-band levels (dB, mean power over each band's frequencies) of the
/// coherent sum of `integrals` over edges spanning `edge`. The grid is built
/// per band for its top frequency and the sums stream over it on every core.
pub fn integral_levels(
    integrals: &[EdgeIntegral],
    edge: (f64, f64),
    resolution: Resolution,
    bands: &Bands,
) -> [f64; BAND_COUNT] {
    std::array::from_fn(|band| {
        let frequencies = bands.frequencies(band);
        let ks: Vec<f64> = frequencies
            .iter()
            .map(|f| 2.0 * PI * f / SPEED_OF_SOUND)
            .collect();
        let k_top = 2.0 * PI * bands.upper_edge(band) / SPEED_OF_SOUND;
        let total = Mutex::new(vec![Complex::ZERO; ks.len()]);
        for integral in integrals {
            let rows = resolution.grid(edge, integral.centers.0, k_top);
            let columns = if integral.second_axis {
                resolution.grid(edge, integral.centers.1, k_top)
            } else {
                vec![(0.0, 1.0)]
            };
            let next = AtomicUsize::new(0);
            const BLOCK: usize = 8;
            let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    scope.spawn(|| {
                        let mut sums = vec![Complex::ZERO; ks.len()];
                        loop {
                            let start = next.fetch_add(BLOCK, Ordering::Relaxed);
                            if start >= rows.len() {
                                break;
                            }
                            for &(z1, w1) in &rows[start..(start + BLOCK).min(rows.len())] {
                                for &(z2, w2) in &columns {
                                    let (length, weight) = (integral.at)(z1, z2);
                                    for (sum, &k) in sums.iter_mut().zip(&ks) {
                                        *sum += Complex::from_polar(weight * w1 * w2, -k * length);
                                    }
                                }
                            }
                        }
                        let mut total = total.lock().unwrap();
                        for (total, sum) in total.iter_mut().zip(sums) {
                            *total += sum;
                        }
                    });
                }
            });
        }
        let total = total.into_inner().unwrap();
        let mean = total.iter().map(|h| h.power()).sum::<f64>() / total.len() as f64;
        10.0 * mean.max(1.0e-30).log10()
    })
}

#[cfg(test)]
#[path = "../../tests/unit/reference/btm.rs"]
mod tests;
