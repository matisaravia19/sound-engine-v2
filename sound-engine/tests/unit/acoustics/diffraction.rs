//! Hardware regressions for edge sources at a thin screen.

use super::synthesis::{AMPLITUDE_REAL, amplitude_index};
use super::{AcousticPipeline, AcousticPipelineConfig, AcousticQuery};
use crate::core::config::*;
use crate::core::error::SoundResult;
use crate::gpu::backend::VkBackend;
use crate::scene::{
    DiffractionEdge, Material, MeshAsset, SceneDescription, SceneManager, SceneObject,
};
use crate::{ListenerPose, PointSource};
use glam::{DVec3, Mat4, Vec3, vec3};
use std::f64::consts::PI;

const IR_SAMPLES: u32 = 16_384;
const SAMPLE_RATE: u32 = 48_000;
const SOURCE: Vec3 = vec3(0.0, 0.0, -5.0);

/// One absorbing thin screen in the plane z = 0 covering x >= 0, with its free
/// edge on the y axis.
fn half_plane() -> SceneDescription {
    let a = vec3(0.0, -40.0, 0.0);
    let b = vec3(40.0, -40.0, 0.0);
    let c = vec3(40.0, 40.0, 0.0);
    let d = vec3(0.0, 40.0, 0.0);
    SceneDescription {
        meshes: vec![MeshAsset {
            id: 1,
            vertices: vec![a, b, c, a, c, d],
            indices: Vec::new(),
        }],
        materials: vec![Material {
            id: 1,
            absorption: [1.0; 8],
            scattering: [0.0; 8],
            transmission: [0.0; 8],
            transmission_phase: [0.0; 8],
            reflection_phase: [0.0; 8],
            roughness: 0.0,
        }],
        objects: vec![SceneObject {
            id: 1,
            mesh_id: 1,
            material_id: 1,
            transform: Mat4::IDENTITY,
            active: true,
        }],
        diffraction_edges: vec![edge()],
    }
}

fn edge() -> DiffractionEdge {
    DiffractionEdge {
        id: 1,
        start: vec3(0.0, 40.0, 0.0),
        end: vec3(0.0, -40.0, 0.0),
        bisector_dir: -Vec3::X,
        edge_angle_radians: std::f32::consts::TAU,
        diffraction_radius: 4.0,
    }
}

fn pipeline(gpu: &VkBackend) -> SoundResult<AcousticPipeline> {
    seeded_pipeline(gpu, 51)
}

fn seeded_pipeline(gpu: &VkBackend, sampling_seed: u32) -> SoundResult<AcousticPipeline> {
    AcousticPipeline::new(
        gpu,
        AcousticPipelineConfig {
            sound: SoundConfig {
                output_channels: OutputChannels::Mono,
                sample_rate: SAMPLE_RATE,
                ir_num_samples: IR_SAMPLES,
            },
            tracing: AcousticsConfig {
                listener_ray_count: 4_194_304,
                // Each strip crossing counts, so two edges in a row take two.
                max_bounces: 2,
                minimum_throughput: 0.0,
                sampling_seed,
                air: None,
            },
            head_model: HeadModelConfig::default(),
        },
    )
}

/// Listener 5 m above the screen plane at x = `offset`, with the source 5 m
/// below the edge. The straight line crosses z = 0 at x = offset / 2:
/// negative offsets are lit, positive ones shadowed.
fn listener(offset: f32) -> Vec3 {
    vec3(offset, 0.0, 5.0)
}

/// Sum of the real pressure over the whole response, in the lowest band. All
/// bands carry the same amplitude here, since there is no air absorption.
fn total_pressure(gpu: &VkBackend, pipeline: &AcousticPipeline, offset: f32) -> SoundResult<f64> {
    let mut manager = SceneManager::new();
    manager.load(half_plane())?;
    let query = AcousticQuery {
        query_id: 0,
        source: PointSource::new(SOURCE),
        listener: ListenerPose::new(listener(offset), -Vec3::Z, Vec3::Y),
    }
    .canonicalized()?;
    let amplitude = pipeline.trace_band_amplitude(gpu, &mut manager, &query)?;
    Ok((0..IR_SAMPLES as usize)
        .map(|sample| f64::from(amplitude[amplitude_index(sample, 0, AMPLITUDE_REAL, 0)]))
        .sum())
}

/// Angle around the edge from the face at -angle/2 of the bisector, with the
/// radial and axial coordinates, as `edgeCoordinates` in diffraction.glsl.
fn edge_coordinates(edge: &DiffractionEdge, point: DVec3) -> (f64, f64, f64) {
    let start = edge.start.as_dvec3();
    let axis = (edge.end - edge.start).normalize().as_dvec3();
    let bisector = edge.bisector_dir.as_dvec3();
    let offset = point - start;
    let axial = offset.dot(axis);
    let radial = offset - axial * axis;
    let side = axis.cross(bisector);
    let theta =
        radial.dot(side).atan2(radial.dot(bisector)) + 0.5 * f64::from(edge.edge_angle_radians);
    (theta, radial.length(), axial)
}

/// Total edge pressure from `source` to `receiver` over the whole edge, by
/// direct numerical integration of the Biot-Tolstoy-Medwin edge sources.
fn edge_source_integral(edge: &DiffractionEdge, source: Vec3, receiver: Vec3) -> f64 {
    let (theta_s, radius_s, axial_s) = edge_coordinates(edge, source.as_dvec3());
    let (theta_r, radius_r, axial_r) = edge_coordinates(edge, receiver.as_dvec3());
    let nu = PI / f64::from(edge.edge_angle_radians);
    let length = f64::from(edge.start.distance(edge.end));
    let steps = 400_000;
    let dz = length / steps as f64;
    (0..steps)
        .map(|step| {
            let z = (step as f64 + 0.5) * dz;
            let m = (radius_s.powi(2) + (z - axial_s).powi(2)).sqrt();
            let l = (radius_r.powi(2) + (z - axial_r).powi(2)).sqrt();
            let x = ((m * l + (z - axial_s) * (z - axial_r)) / (radius_s * radius_r)).max(1.0);
            let cosh_nu_eta = (nu * x.acosh()).cosh();
            let beta: f64 = [-1.0, 1.0]
                .iter()
                .flat_map(|a| [-1.0, 1.0].map(|b| nu * (PI + a * theta_s + b * theta_r)))
                .map(|phi| phi.sin() / (cosh_nu_eta - phi.cos()))
                .sum();
            -nu / (4.0 * PI) * beta / (m * l) * dz
        })
        .sum()
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn traced_edge_sound_matches_the_edge_source_integral() -> SoundResult<()> {
    // The traced paths sample the edge where they cross its strip; their sum
    // must match integrating the same edge sources along the whole edge.
    let gpu = VkBackend::new()?;
    let pipeline = pipeline(&gpu)?;
    for offset in [-2.0_f32, 0.5, 2.0, 6.0] {
        let direct = if offset < 0.0 {
            1.0 / f64::from(listener(offset).distance(SOURCE))
        } else {
            0.0
        };
        let traced = total_pressure(&gpu, &pipeline, offset)? - direct;
        let expected = edge_source_integral(&edge(), SOURCE, listener(offset));
        println!("offset={offset} traced={traced} expected={expected}");
        assert!(
            (traced / expected - 1.0).abs() < 0.05,
            "offset {offset}: traced {traced}, expected {expected}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn sound_stays_continuous_across_the_shadow_boundary() -> SoundResult<()> {
    // Just outside the shadow the listener hears the direct sound and the
    // edge sound; just inside, only the edge sound. Their totals must agree,
    // because the edge sound makes up for the direct sound being cut.
    let gpu = VkBackend::new()?;
    let pipeline = pipeline(&gpu)?;
    let lit = total_pressure(&gpu, &pipeline, -0.05)?;
    let shadowed = total_pressure(&gpu, &pipeline, 0.05)?;
    let direct = 1.0 / f64::from(listener(0.0).distance(SOURCE));
    println!("lit={lit} shadowed={shadowed} direct={direct}");
    assert!(
        (lit - shadowed).abs() < 0.05 * direct,
        "lit {lit}, shadowed {shadowed}, direct {direct}"
    );
    Ok(())
}

/// An absorbing barrier 1 m thick: top face z = 0 for x in [0, 1], side faces
/// going down from both top corners, each corner an edge along y.
fn thick_barrier() -> SceneDescription {
    let quad = |a: Vec3, b: Vec3, c: Vec3, d: Vec3| [a, b, c, a, c, d];
    let vertices = [
        quad(
            vec3(0.0, -40.0, 0.0),
            vec3(1.0, -40.0, 0.0),
            vec3(1.0, 40.0, 0.0),
            vec3(0.0, 40.0, 0.0),
        ),
        quad(
            vec3(0.0, -40.0, -40.0),
            vec3(0.0, -40.0, 0.0),
            vec3(0.0, 40.0, 0.0),
            vec3(0.0, 40.0, -40.0),
        ),
        quad(
            vec3(1.0, -40.0, -40.0),
            vec3(1.0, -40.0, 0.0),
            vec3(1.0, 40.0, 0.0),
            vec3(1.0, 40.0, -40.0),
        ),
    ]
    .concat();
    let mut scene = half_plane();
    scene.meshes[0].vertices = vertices;
    scene.diffraction_edges = barrier_edges().to_vec();
    scene
}

/// Corner edges of the 1 m thick barrier. Their strips are narrow, since a
/// path bending at one corner takes its direction toward the crossing of the
/// other's strip rather than toward the edge point beside it; that error
/// grows with the strip width.
fn barrier_edges() -> [DiffractionEdge; 2] {
    let corner = |id, x: f32, outward: f32| DiffractionEdge {
        id,
        start: vec3(x, 40.0, 0.0),
        end: vec3(x, -40.0, 0.0),
        bisector_dir: vec3(outward, 0.0, 1.0).normalize(),
        edge_angle_radians: 1.5 * std::f32::consts::PI,
        diffraction_radius: 0.1,
    };
    [corner(1, 0.0, -1.0), corner(2, 1.0, 1.0)]
}

/// beta of `edge` at axial position `z` between `a` and `b`.
fn directivity(edge: &DiffractionEdge, a: DVec3, z: f64, b: DVec3) -> f64 {
    let (theta_a, radius_a, axial_a) = edge_coordinates(edge, a);
    let (theta_b, radius_b, axial_b) = edge_coordinates(edge, b);
    let nu = PI / f64::from(edge.edge_angle_radians);
    let m = (radius_a.powi(2) + (z - axial_a).powi(2)).sqrt();
    let l = (radius_b.powi(2) + (z - axial_b).powi(2)).sqrt();
    let x = ((m * l + (z - axial_a) * (z - axial_b)) / (radius_a * radius_b)).max(1.0);
    let cosh_nu_eta = (nu * x.acosh()).cosh();
    [-1.0, 1.0]
        .iter()
        .flat_map(|s| [-1.0, 1.0].map(|t| nu * (PI + s * theta_a + t * theta_b)))
        .map(|phi| phi.sin() / (cosh_nu_eta - phi.cos()))
        .sum()
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn sound_bends_over_both_edges_of_a_thick_barrier() -> SoundResult<()> {
    // Source and listener sit below the top on either side, so the only sound
    // goes listener, near corner, far corner, source. Paths reach it by
    // bending at the near corner's edge points; their sum must match the
    // double integral of the two edges' sources. Few paths cross the narrow
    // strips, so the result is averaged over several seeds.
    let gpu = VkBackend::new()?;
    let source = vec3(-2.0, 0.0, -1.0);
    let listener_position = vec3(3.0, 0.0, -1.5);
    let mut manager = SceneManager::new();
    manager.load(thick_barrier())?;
    let query = AcousticQuery {
        query_id: 0,
        source: PointSource::new(source),
        listener: ListenerPose::new(listener_position, -Vec3::Z, Vec3::Y),
    }
    .canonicalized()?;
    const SEEDS: u32 = 8;
    let mut traced = 0.0;
    for seed in 0..SEEDS {
        let pipeline = seeded_pipeline(&gpu, 51 + seed)?;
        let amplitude = pipeline.trace_band_amplitude(&gpu, &mut manager, &query)?;
        traced += (0..IR_SAMPLES as usize)
            .map(|sample| f64::from(amplitude[amplitude_index(sample, 0, AMPLITUDE_REAL, 0)]))
            .sum::<f64>()
            / f64::from(SEEDS);
    }

    let [far, near] = barrier_edges();
    let (s, r) = (source.as_dvec3(), listener_position.as_dvec3());
    let nu = 2.0 / 3.0;
    let (steps, half) = (1_600, 16.0);
    let dz = 2.0 * half / steps as f64;
    let at = |x: f64, z: f64| DVec3::new(x, -z, 0.0);
    let mut expected = 0.0;
    for i in 0..steps {
        // Edge coordinates run along -y from y = 40.
        let near_z = 40.0 - half + (i as f64 + 0.5) * dz;
        let near_point = at(1.0, near_z - 40.0);
        for j in 0..steps {
            let far_z = 40.0 - half + (j as f64 + 0.5) * dz;
            let far_point = at(0.0, far_z - 40.0);
            let first = directivity(&near, r, near_z, far_point);
            let second = directivity(&far, near_point, far_z, s);
            let legs =
                r.distance(near_point) * near_point.distance(far_point) * far_point.distance(s);
            expected += (nu / (4.0 * PI)).powi(2) * first * second / legs * dz * dz;
        }
    }
    println!("traced={traced} expected={expected}");
    assert!(
        (traced / expected - 1.0).abs() < 0.1,
        "traced {traced}, expected {expected}"
    );
    Ok(())
}
