//! BRAS RS5/RS6 geometry, matching the measured-reference benchmark.
use super::geometry;
use glam::{Mat4, Vec3, vec3};
use sound_engine::scene::{
    BAND_CENTERS_HZ, BandValues, DiffractionEdge, Material, MeshAsset, SceneDescription,
    SceneObject,
};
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
/// authored diffraction edges and optional mass-law transmission.
pub fn scene(setup: Setup, radius: f32, diffraction: bool, transmission: bool) -> SceneDescription {
    // BRAS uses Z up. Positions.csv explicitly maps (X,Y,Z) to engine (X,Z,Y).
    let mut scene =
        geometry::scene_from_walls(vec![geometry::quad_y(0.0, -20.0, 20.0, -20.0, 20.0)], 0.0);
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
    // Rigid apart from the transmitted energy, which leaves the reflection.
    let panel = if !transmission {
        Panel::default()
    } else if matches!(setup, Setup::Partition) {
        mass_law(PARTITION_SURFACE_DENSITY)
    } else {
        // Crossing the hollow block passes two walls; their cavity is ignored.
        // Reflection sees the outer wall alone.
        let wall = mass_law(BLOCK_WALL_SURFACE_DENSITY);
        Panel {
            transmission: wall.transmission.map(|tau| tau * tau),
            transmission_phase: wall.transmission_phase.map(|phi| 2.0 * phi),
            ..wall
        }
    };
    scene.materials.push(Material {
        id: 2,
        absorption: panel.transmission,
        scattering: [0.0; 8],
        transmission: panel.transmission,
        transmission_phase: panel.transmission_phase,
        reflection_phase: panel.reflection_phase,
        roughness: 0.0,
    });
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

/// Per-band response of a panel; the default is rigid.
#[derive(Default)]
struct Panel {
    transmission: BandValues,
    transmission_phase: BandValues,
    reflection_phase: BandValues,
}

/// Normal-incidence response of a limp panel per octave band. With
/// x = omega m / 2 rho c it transmits t = 1 / (1 + j x), the energy fraction
/// 1 / (1 + x^2) at phase -atan(x), and reflects r = 1 - t = j x / (1 + j x),
/// at phase atan(1 / x). BRAS gives only surface densities; stiffness and
/// coincidence are ignored.
fn mass_law(surface_density: f32) -> Panel {
    const AIR_IMPEDANCE: f32 = 1.21 * 343.0;
    let ratio = BAND_CENTERS_HZ
        .map(|frequency| std::f32::consts::PI * frequency * surface_density / AIR_IMPEDANCE);
    Panel {
        transmission: ratio.map(|x| 1.0 / (1.0 + x * x)),
        transmission_phase: ratio.map(|x| -x.atan()),
        reflection_phase: ratio.map(|x| (1.0 / x).atan()),
    }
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
