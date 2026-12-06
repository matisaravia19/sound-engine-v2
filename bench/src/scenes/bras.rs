//! The measured BRAS setups (Aspöck et al., CC BY-SA 4.0) as the bench
//! traces them, and the RS5/RS6 geometry built here instead of in the
//! prepared fixtures.
use super::{PositionPair, edges, geometry, read_positions, read_scene};
use glam::{Mat4, Vec3, vec3};
use sound_engine::scene::{
    BAND_CENTERS_HZ, BAND_COUNT, Complex, DiffractionEdge, Material, MeshAsset, SceneDescription,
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
/// RS5 and RS6 are built by [`scene`], with diffraction and mass-law
/// transmission. The surveyed CR rooms come without authored edges, so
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
        Some(setup) => scene(setup, EDGE_RADIUS, true, true),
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

/// Surface density of the 25 mm MDF partition (`mat_MDF25mmB`) in kg/m^2.
const PARTITION_SURFACE_DENSITY: f32 = 18.56;
/// Surface density of the 12 mm MDF block walls (`mat_MDF12mm`) in kg/m^2.
const BLOCK_WALL_SURFACE_DENSITY: f32 = 8.91;
/// Bottom of the closed solids, below the floor so that paths inside them
/// reflect off the floor instead of leaving through their base.
const BELOW_FLOOR: f32 = -0.01;
/// Half thickness of the thin-screen partition in meters, well below the
/// ray offset, so connections from its edges clear its top face.
const PARTITION_HALF_THICKNESS: f32 = 0.0001;

/// Builds the measured screen or block as a closed solid, with optional
/// authored diffraction edges and optional limp-panel (mass-law) transmission.
pub fn scene(setup: Setup, radius: f32, diffraction: bool, transmission: bool) -> SceneDescription {
    // BRAS uses Z up. Positions.csv explicitly maps (X,Y,Z) to engine (X,Z,Y).
    let mut scene =
        geometry::scene_from_walls(vec![geometry::quad_y(0.0, -20.0, 20.0, -20.0, 20.0)], 1.0);
    let (walls, edges) = if matches!(setup, Setup::Partition) {
        // Thin-screen approximation of the 25 mm partition, with its edges on
        // the mid-plane. It is a closed box, as transmission requires, but
        // only 0.2 mm thick: a real 25 mm box would block the edges' own
        // connections to the source. Height and span come from RS5_RIR.png;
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
    // Rigid faces; with transmission, a limp panel. Crossing the hollow
    // block passes two walls: their cavity is ignored and they count as one
    // panel of their combined mass.
    let material = if !transmission {
        Material {
            id: 2,
            reflection: [Complex::real(1.0); BAND_COUNT],
            transmission: [Complex::ZERO; BAND_COUNT],
            scattering: [0.0; BAND_COUNT],
        }
    } else {
        let surface_density = if matches!(setup, Setup::Partition) {
            PARTITION_SURFACE_DENSITY
        } else {
            2.0 * BLOCK_WALL_SURFACE_DENSITY
        };
        let factors =
            BAND_CENTERS_HZ.map(|frequency| limp_panel_factors(surface_density, frequency));
        Material {
            id: 2,
            reflection: factors.map(|(reflection, _)| reflection),
            transmission: factors.map(|(_, transmission)| transmission),
            scattering: [0.0; BAND_COUNT],
        }
    };
    scene.materials.push(material);
    scene.objects.push(SceneObject {
        id: 2,
        mesh_id: 2,
        material_id: 2,
        transform: Mat4::IDENTITY,
        active: true,
    });
    if diffraction {
        scene.diffraction_edges = edges;
    }
    scene
}

/// Closed axis-aligned box whose triangles wind counter-clockwise seen from
/// outside, as transmission requires.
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

/// Characteristic impedance of air `rho c` in kg/(m^2 s), at about 20 C.
const AIR_IMPEDANCE: f64 = 413.0;

/// Reflection and transmission factors of a limp panel of `surface_density`
/// kg/m^2 at `frequency_hz`, at normal incidence: `1 / (1 - j b)` and
/// `-j b / (1 - j b)` for `b = 2 rho c / (omega m)`.
///
/// Opposite pressures on its faces push the panel as a whole, which moves
/// its mass and radiates on the far side; it lags the pressure, so the sound
/// let through lags too. Its faces are rigid: nothing is absorbed, and the
/// transmitted energy, `b^2 / (1 + b^2)`, is the mass law.
fn limp_panel_factors(surface_density: f32, frequency_hz: f32) -> (Complex, Complex) {
    let omega_mass = std::f64::consts::TAU * f64::from(frequency_hz) * f64::from(surface_density);
    let b = 2.0 * AIR_IMPEDANCE / omega_mass;
    // 1 / (1 - j b) = (1 + j b) / (1 + b^2).
    let scale = 1.0 / (1.0 + b * b);
    let reflection = Complex::new(scale as f32, (b * scale) as f32);
    let transmission = Complex::new((b * b * scale) as f32, (-b * scale) as f32);
    (reflection, transmission)
}

#[cfg(test)]
#[path = "../../tests/unit/scenes/bras.rs"]
mod tests;
