//! The measured BRAS setups (Aspöck et al., CC BY-SA 4.0) as the bench
//! traces them, and the RS5/RS6 geometry built here instead of in the
//! prepared fixtures.
use super::{PositionPair, edges, geometry, read_positions, read_scene};
use glam::{Mat4, Vec3, vec3};
use sound_engine::scene::{
    BAND_COUNT, BandValues, Complex, DiffractionEdge, Material, MeshAsset, SceneDescription,
    SceneObject,
};
use std::io;
use std::path::Path;

/// Strip width of the RS5/RS6 edges, the one the prepared fixtures give
/// their authored edges.
const EDGE_RADIUS: f32 = 1.25;

/// Scene and measured pairs of the setup `name` in a prepared fixtures
/// directory, which holds `<name>.csv` and, except for RS5/RS6, `<name>.scene`.
///
/// RS5 and RS6 are built by [`scene`], with diffraction. The surveyed CR rooms come without authored edges, so
/// theirs are inferred from the mesh, with the measured positions marking
/// the air side.
pub fn read_setup(
    directory: &Path,
    name: &str,
) -> io::Result<(SceneDescription, Vec<PositionPair>)> {
    let pairs = read_positions(directory.join(format!("{name}.csv")))?;
    let setup = if name.starts_with("RS5") {
        Some(Setup::Partition)
    } else if name.starts_with("RS6") {
        Some(Setup::Block)
    } else {
        None
    };
    let mut description = match setup {
        Some(setup) => scene(setup),
        None => read_scene(directory.join(format!("{name}.scene")))?,
    };
    if name.starts_with("CR") && description.diffraction_edges.is_empty() {
        let air: Vec<Vec3> = pairs
            .iter()
            .flat_map(|pair| [pair.source, pair.listener])
            .collect();
        description.diffraction_edges = edges::infer(&edges::triangles(&description), &air);
    }
    Ok((description, pairs))
}
/// Measured geometry used by the RS5 and RS6 comparisons.
#[derive(Clone, Copy)]
pub enum Setup {
    /// RS5: a thin vertical partition above a rigid floor.
    Partition,
    /// RS6: the rigid outer envelope of a hollow-block assembly.
    Block,
}

/// Absorption and scattering of the BRAS materials of RS5 and RS6, per
/// octave from 62.5 Hz to 8 kHz: the mean of the published third-octave
/// values inside each octave, as `prepare_bras_extended.py` writes them for
/// the other setups. BRAS gives no transmission, so every surface is opaque.
mod materials {
    use sound_engine::scene::BandValues;

    /// Floor tiles (`mat_Tiles`).
    pub const TILES: (BandValues, BandValues) = (
        [0.0053, 0.0097, 0.0117, 0.018, 0.0223, 0.0277, 0.026, 0.031],
        [0.05, 0.05, 0.05, 0.0607, 0.0853, 0.1213, 0.1713, 0.242],
    );
    /// The 25 mm MDF partition of RS5 (`mat_MDF25mmB_plane_00deg`).
    pub const MDF_25MM: (BandValues, BandValues) = (
        [0.01, 0.021, 0.0223, 0.028, 0.0313, 0.0373, 0.051, 0.0383],
        [0.05, 0.05, 0.05, 0.05, 0.05, 0.0547, 0.0763, 0.1083],
    );
    /// The 12 mm MDF walls of the RS6 block (`mat_MDF12mm_plane_00deg`).
    pub const MDF_12MM: (BandValues, BandValues) = (
        [0.01, 0.0267, 0.031, 0.037, 0.0427, 0.0533, 0.0717, 0.061],
        [0.05, 0.05, 0.05, 0.05, 0.05, 0.0547, 0.0763, 0.1083],
    );
}

/// An opaque material reflecting `sqrt(1 - absorption)` per band, without a
/// phase change, as absorption tables give no phase.
fn opaque(id: u32, (absorption, scattering): (BandValues, BandValues)) -> Material {
    Material {
        id,
        reflection: absorption.map(|a| Complex::real((1.0 - a).sqrt())),
        transmission: [Complex::ZERO; BAND_COUNT],
        scattering,
    }
}

/// Bottom of the closed solids, below the floor so that paths inside them
/// reflect off the floor instead of leaving through their base.
const BELOW_FLOOR: f32 = -0.01;
/// Half thickness of the thin-screen partition in meters, well below the
/// ray offset, so connections from its edges clear its top face.
const PARTITION_HALF_THICKNESS: f32 = 0.0001;

/// Builds the measured screen or block as a closed solid on the tiled
/// floor, with authored diffraction edges.
pub fn scene(setup: Setup) -> SceneDescription {
    let radius = EDGE_RADIUS;
    // BRAS uses Z up. Positions.csv explicitly maps (X,Y,Z) to engine (X,Z,Y).
    let mut scene =
        geometry::scene_from_walls(vec![geometry::quad_y(0.0, -20.0, 20.0, -20.0, 20.0)], 1.0);
    scene.materials[0] = opaque(1, materials::TILES);
    let (walls, edges) = if matches!(setup, Setup::Partition) {
        // Thin-screen approximation of the 25 mm partition, with its edges on
        // the mid-plane. It is a closed box only 0.2 mm thick: a real 25 mm
        // box would block the edges' own connections to the source. Height and span come from RS5_RIR.png;
        // no RIR was used to adjust them.
        let (x, height, z0, z1) = (5.4995, 2.066, 2.985 - 4.75 / 2.0, 2.985 + 4.75 / 2.0);
        (
            cuboid(
                vec3(x - PARTITION_HALF_THICKNESS, BELOW_FLOOR, z0),
                vec3(x + PARTITION_HALF_THICKNESS, height, z1),
            ),
            vec![
                edge(
                    1,
                    vec3(x, height, z0),
                    vec3(x, height, z1),
                    Vec3::Y,
                    std::f32::consts::TAU,
                    radius,
                ),
                edge(
                    2,
                    vec3(x, 0.0, z0),
                    vec3(x, height, z0),
                    -Vec3::Z,
                    std::f32::consts::TAU,
                    radius,
                ),
                edge(
                    3,
                    vec3(x, 0.0, z1),
                    vec3(x, height, z1),
                    Vec3::Z,
                    std::f32::consts::TAU,
                    radius,
                ),
            ],
        )
    } else {
        let (x0, x1, height, z0, z1) = (5.5 - 0.36, 5.5 + 0.36, 0.72, 2.985 - 2.07, 2.985 + 2.07);
        let n = std::f32::consts::FRAC_1_SQRT_2;
        let angle = 1.5 * std::f32::consts::PI;
        // The hollow-block assembly is represented by its measured outer envelope.
        (
            cuboid(vec3(x0, BELOW_FLOOR, z0), vec3(x1, height, z1)),
            vec![
                edge(
                    1,
                    vec3(x0, height, z0),
                    vec3(x0, height, z1),
                    vec3(-n, n, 0.0),
                    angle,
                    radius,
                ),
                edge(
                    2,
                    vec3(x1, height, z0),
                    vec3(x1, height, z1),
                    vec3(n, n, 0.0),
                    angle,
                    radius,
                ),
                edge(
                    3,
                    vec3(x0, 0.0, z0),
                    vec3(x0, height, z0),
                    vec3(-n, 0.0, -n),
                    angle,
                    radius,
                ),
                edge(
                    4,
                    vec3(x1, 0.0, z0),
                    vec3(x1, height, z0),
                    vec3(n, 0.0, -n),
                    angle,
                    radius,
                ),
                edge(
                    5,
                    vec3(x0, 0.0, z1),
                    vec3(x0, height, z1),
                    vec3(-n, 0.0, n),
                    angle,
                    radius,
                ),
                edge(
                    6,
                    vec3(x1, 0.0, z1),
                    vec3(x1, height, z1),
                    vec3(n, 0.0, n),
                    angle,
                    radius,
                ),
                edge(
                    7,
                    vec3(x0, height, z0),
                    vec3(x1, height, z0),
                    vec3(0.0, n, -n),
                    angle,
                    radius,
                ),
                edge(
                    8,
                    vec3(x0, height, z1),
                    vec3(x1, height, z1),
                    vec3(0.0, n, n),
                    angle,
                    radius,
                ),
            ],
        )
    };
    scene.meshes.push(MeshAsset {
        id: 2,
        vertices: walls,
        indices: Vec::new(),
    });
    let material = opaque(
        2,
        match setup {
            Setup::Partition => materials::MDF_25MM,
            Setup::Block => materials::MDF_12MM,
        },
    );
    scene.materials.push(material);
    scene.objects.push(SceneObject {
        id: 2,
        mesh_id: 2,
        material_id: 2,
        transform: Mat4::IDENTITY,
        active: true,
    });
    scene.diffraction_edges = edges;
    scene
}

/// Closed axis-aligned box whose triangles wind counter-clockwise seen from
/// outside.
fn cuboid(min: Vec3, max: Vec3) -> Vec<Vec3> {
    let flip = |face: Vec<Vec3>| geometry::quad(face[0], face[5], face[2], face[1]);
    // quad_x and quad_z face +X and +Z; quad_y faces -Y.
    [
        geometry::quad_x(max.x, min.y, max.y, min.z, max.z),
        flip(geometry::quad_x(min.x, min.y, max.y, min.z, max.z)),
        geometry::quad_y(min.y, min.x, max.x, min.z, max.z),
        flip(geometry::quad_y(max.y, min.x, max.x, min.z, max.z)),
        geometry::quad_z(max.z, min.x, max.x, min.y, max.y),
        flip(geometry::quad_z(min.z, min.x, max.x, min.y, max.y)),
    ]
    .concat()
}

fn edge(
    id: u32,
    start: Vec3,
    end: Vec3,
    bisector_dir: Vec3,
    angle: f32,
    radius: f32,
) -> DiffractionEdge {
    DiffractionEdge {
        id,
        start,
        end,
        bisector_dir,
        edge_angle_radians: angle,
        diffraction_radius: radius,
    }
}

#[cfg(test)]
#[path = "../../tests/unit/scenes/bras.rs"]
mod tests;
