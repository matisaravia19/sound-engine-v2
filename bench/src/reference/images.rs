//! Image sources of planar rooms.
//!
//! Mirroring a monopole across infinite planes is exact for rigid planes. For
//! other planes each image takes the material's reflection factor once per
//! plane it meets, the same at every angle, as the engine's materials do.

use super::{Arrival, BandGain, gain_power};
use glam::{DVec3, Vec3};

/// Direct sound and every image across the planes `x = 0` and `x = length`
/// with at most `max_order` reflections, each multiplying by `reflection`.
pub fn parallel_planes(
    length: f64,
    source: Vec3,
    listener: Vec3,
    max_order: u32,
    reflection: BandGain,
) -> Vec<Arrival> {
    let (source, listener) = (source.as_dvec3(), listener.as_dvec3());
    let cells = max_order as i32 + 1;
    let mut arrivals = Vec::new();
    for cell in -cells..=cells {
        for parity in 0..=1 {
            let order = (2 * cell - parity).unsigned_abs();
            if order <= max_order {
                let image = DVec3::new(
                    image_coordinate(length, source.x, cell, parity),
                    source.y,
                    source.z,
                );
                let length = image.distance(listener);
                arrivals.push(Arrival::spherical(length).times(gain_power(reflection, order)));
            }
        }
    }
    arrivals
}

/// Direct sound and every image of a closed box `[0, size]` with at most
/// `max_order` reflections, each multiplying by `reflection`.
pub fn shoebox(
    size: Vec3,
    source: Vec3,
    listener: Vec3,
    max_order: u32,
    reflection: BandGain,
) -> Vec<Arrival> {
    let cells = max_order as i32 + 1;
    let listener = listener.as_dvec3();
    shoebox_images(size, source, [cells; 3])
        .filter(|&(_, orders)| orders.iter().sum::<u32>() <= max_order)
        .map(|(image, orders)| {
            let order = orders.iter().sum::<u32>();
            Arrival::spherical(image.distance(listener)).times(gain_power(reflection, order))
        })
        .collect()
}

/// Every image of a rigid closed box `[0, size]` whose path is at most
/// `max_length` long: the exact response over that window, since mirroring
/// in every cell solves the wave equation with rigid walls.
pub fn rigid_shoebox_within(
    size: Vec3,
    source: Vec3,
    listener: Vec3,
    max_length: f64,
) -> Vec<Arrival> {
    // Image coordinates are 2nL +/- s; one cell beyond the radius bound
    // covers the source and listener offsets inside the room.
    let cells = size
        .as_dvec3()
        .to_array()
        .map(|side| (max_length / (2.0 * side)).ceil() as i32 + 1);
    shoebox_images(size, source, cells)
        .map(|(image, _)| Arrival::spherical(image.distance(listener.as_dvec3())))
        .filter(|arrival| arrival.length <= max_length)
        .collect()
}

/// Images of a box source over `-cells..=cells` per axis, with their
/// reflection orders along each axis.
fn shoebox_images(
    size: Vec3,
    source: Vec3,
    cells: [i32; 3],
) -> impl Iterator<Item = (DVec3, [u32; 3])> {
    let (size, source) = (size.as_dvec3(), source.as_dvec3());
    let axis = move |axis: usize| {
        let (length, coordinate) = (size[axis], source[axis]);
        (-cells[axis]..=cells[axis]).flat_map(move |cell| {
            (0..=1).map(move |parity| {
                (
                    image_coordinate(length, coordinate, cell, parity),
                    (2 * cell - parity).unsigned_abs(),
                )
            })
        })
    };
    axis(0).flat_map(move |(x, ox)| {
        axis(1).flat_map(move |(y, oy)| {
            axis(2).map(move |(z, oz)| (DVec3::new(x, y, z), [ox, oy, oz]))
        })
    })
}

/// Coordinate of the image in room cell `cell`, mirrored when `parity` is 1.
fn image_coordinate(length: f64, source: f64, cell: i32, parity: i32) -> f64 {
    2.0 * f64::from(cell) * length
        + if parity == 0 {
            source
        } else {
            -source
        }
}
