use glam::{Mat4, Vec3, vec3};
use sound_engine::acoustics::{
    AcousticPipeline, AcousticPipelineConfig, AcousticQuery, IrSnapshot,
};
use sound_engine::core::config::{AcousticsConfig, OutputChannels, SoundConfig};
use sound_engine::core::error::{SoundError, SoundResult};
use sound_engine::gpu::backend::VkBackend;
use sound_engine::scene::{
    DiffractionEdge, Material, MeshAsset, SceneDescription, SceneManager, SceneObject,
};
use sound_engine::{ListenerPose, PointSource};

const SAMPLE_RATE: u32 = 48_000;
const IR_SAMPLES: u32 = SAMPLE_RATE;

#[test]
#[ignore = "requires Vulkan; run hardware tests serially"]
fn listener_transport_matches_reference() -> SoundResult<()> {
    let gpu = VkBackend::new()?;
    validate_direct_and_ray_count_invariance(&gpu)?;
    validate_occlusion(&gpu)?;
    validate_reflection(&gpu)?;
    validate_diffraction_convergence_and_radius(&gpu)?;
    println!("listener-backward validation passed");
    Ok(())
}

fn validate_direct_and_ray_count_invariance(gpu: &VkBackend) -> SoundResult<()> {
    let query = AcousticQuery {
        query_id: 1,
        source: PointSource::new(Vec3::ZERO),
        listener: ListenerPose::new(Vec3::X, -Vec3::Z, Vec3::Y),
    };
    let low = trace(gpu, empty_scene(), config(64, 0), query)?;
    let high = trace(gpu, empty_scene(), config(16_384, 0), query)?;
    let low_sum = signed_channel_sum(&low);
    let high_sum = signed_channel_sum(&high);
    require(
        (low_sum - 1.0).abs() < 1.0e-5,
        "direct path amplitude must equal 1 / distance",
    )?;
    require(
        (low_sum - high_sum).abs() < 1.0e-6,
        "direct path must not scale with listener ray count",
    )?;
    require(
        nonzero_samples(&low) == 1,
        "direct pressure must be deposited into a single sample",
    )?;
    require(
        low.samples[nearest_arrival_sample(1.0)].left > 0.0,
        "direct path must arrive at the sample nearest its travel time",
    )
}

fn validate_occlusion(gpu: &VkBackend) -> SoundResult<()> {
    let query = AcousticQuery {
        query_id: 2,
        source: PointSource::new(vec3(-1.0, 0.0, 0.0)),
        listener: ListenerPose::new(vec3(1.0, 0.0, 0.0), -Vec3::Z, Vec3::Y),
    };
    let ir = trace(gpu, occluding_wall_scene(), config(4_096, 0), query)?;
    require(
        channel_sum(&ir) == 0.0,
        "occluding wall must remove the direct path",
    )
}

fn validate_reflection(gpu: &VkBackend) -> SoundResult<()> {
    // Unequal wall distances and swapped endpoints check the same physical
    // reflection from two independent sets of rays connected to the source.
    let a = vec3(1.1, -0.3, 0.2);
    let b = vec3(2.7, 0.8, -0.4);
    for (source, listener) in [(a, b), (b, a)] {
        for seed in [7, 8, 9] {
            let mut scene = reflection_scene();
            scene.objects[0].transform = Mat4::from_translation(-2.0 * Vec3::X);
            scene.materials[0].roughness = 0.0;
            // The wall becomes GPU material 1 after sorting, exercising the
            // packed material array stride rather than only its first record.
            scene.materials.push(Material {
                id: 0,
                absorption: [1.0; 8],
                scattering: [0.0; 8],
                transmission: [0.0; 8],
                transmission_phase: [0.0; 8],
                reflection_phase: [0.0; 8],
                roughness: 0.0,
            });
            let mut settings = config(65_536, 1);
            settings.sound.ir_num_samples = 2_048;
            settings.tracing.sampling_seed = seed;
            let query = AcousticQuery {
                query_id: 3,
                source: PointSource::new(source),
                listener: ListenerPose::new(listener, -Vec3::Z, Vec3::Y),
            };
            let ir = trace(gpu, scene, settings, query)?;
            let reflected_distance = vec3(-source.x, source.y, source.z).distance(listener);
            let expected_pressure = 0.75_f32.sqrt() / reflected_distance;
            let measured_pressure = signed_channel_sum(&ir) - source.distance(listener).recip();
            // The sum is dominated by the lowest band, whose Fresnel cone seen
            // from 1.1 m is wider than a steradian: it reaches toward grazing
            // directions past the wall's 20 m half-width and returns about 3%
            // less than an infinite plane (see specularWeights).
            require_relative_close(
                measured_pressure,
                expected_pressure,
                0.04,
                "smooth reflection pressure must agree with the planar reference within 4%",
            )?;
            let cutoff = ((source.distance(listener) + reflected_distance) * 0.5 / 343.0
                * SAMPLE_RATE as f32) as usize;
            let mut mass = 0.0;
            let mut moment = 0.0;
            for (index, sample) in ir.samples.iter().enumerate().skip(cutoff) {
                mass += sample.left;
                moment += index as f32 * sample.left;
            }
            let centroid = moment / mass;
            let expected_sample = reflected_distance / 343.0 * SAMPLE_RATE as f32;
            require(
                (centroid - expected_sample).abs() <= 0.5,
                "smooth reflection must arrive at the sample nearest the image distance",
            )?;
            println!(
                "reflection seed={seed} source_x={} pressure={measured_pressure:.8} expected={expected_pressure:.8} delay_error_samples={:.4}",
                source.x,
                centroid - expected_sample
            );
        }
    }
    Ok(())
}

fn validate_diffraction_convergence_and_radius(gpu: &VkBackend) -> SoundResult<()> {
    let query = AcousticQuery {
        query_id: 4,
        source: PointSource::new(vec3(1.0, 0.0, -1.0)),
        listener: ListenerPose::new(vec3(-1.0, 0.0, 0.5), -Vec3::Z, Vec3::Y),
    };
    let baseline = trace(gpu, diffraction_scene(None), config(65_536, 1), query)?;
    require(
        channel_sum(&baseline) == 0.0,
        "diffraction test direct path must be occluded",
    )?;

    let low = trace(gpu, diffraction_scene(Some(1.0)), config(65_536, 1), query)?;
    let high = trace(
        gpu,
        diffraction_scene(Some(1.0)),
        config(1_048_576, 1),
        query,
    )?;
    require(
        channel_energy(&high) > 0.0,
        "an authored edge must carry sound into the shadow",
    )?;
    require_relative_close(
        channel_energy(&low),
        channel_energy(&high),
        0.15,
        "diffraction energy must converge without ray-count scaling",
    )?;

    // The strip width is part of the model: distances and directions closer
    // than the strip are not resolved, so the shadow sound depends on it
    // (about 4x between 0.5 m and 1 m strips here). Only check that every
    // width still carries sound into the shadow.
    for radius in [0.5, 2.0] {
        let other = trace(
            gpu,
            diffraction_scene(Some(radius)),
            config(1_048_576, 1),
            query,
        )?;
        require(
            channel_energy(&other) > 0.0,
            "an authored edge must carry sound into the shadow at any strip width",
        )?;
    }
    Ok(())
}

fn trace(
    gpu: &VkBackend,
    description: SceneDescription,
    config: AcousticPipelineConfig,
    query: AcousticQuery,
) -> SoundResult<IrSnapshot> {
    let mut scene = SceneManager::new();
    scene.load(description)?;
    let pipeline = AcousticPipeline::new(gpu, config)?;
    pipeline.build_ir(gpu, &mut scene, query)
}

fn config(listener_ray_count: u32, max_bounces: u32) -> AcousticPipelineConfig {
    AcousticPipelineConfig {
        sound: SoundConfig {
            output_channels: OutputChannels::Mono,
            sample_rate: SAMPLE_RATE,
            ir_num_samples: IR_SAMPLES,
        },
        tracing: AcousticsConfig {
            listener_ray_count,
            max_bounces,
            minimum_throughput: 1.0e-6,
            sampling_seed: 7,
            air: None,
            band_count: 8,
        },
        head_model: Default::default(),
    }
}

fn empty_scene() -> SceneDescription {
    SceneDescription::default()
}

fn occluding_wall_scene() -> SceneDescription {
    wall_scene(
        vec![
            vec3(0.0, -2.0, -2.0),
            vec3(0.0, 2.0, -2.0),
            vec3(0.0, 2.0, 2.0),
            vec3(0.0, -2.0, -2.0),
            vec3(0.0, 2.0, 2.0),
            vec3(0.0, -2.0, 2.0),
        ],
        1.0,
        0.0,
    )
}

fn reflection_scene() -> SceneDescription {
    let extent = 20.0;
    wall_scene(
        vec![
            vec3(2.0, -extent, -extent),
            vec3(2.0, extent, -extent),
            vec3(2.0, extent, extent),
            vec3(2.0, -extent, -extent),
            vec3(2.0, extent, extent),
            vec3(2.0, -extent, extent),
        ],
        0.25,
        0.02,
    )
}

fn diffraction_scene(radius: Option<f32>) -> SceneDescription {
    let mut scene = wall_scene(
        vec![
            vec3(0.0, -2.0, -3.0),
            vec3(0.0, 2.0, -3.0),
            vec3(0.0, 2.0, 0.0),
            vec3(0.0, -2.0, -3.0),
            vec3(0.0, 2.0, 0.0),
            vec3(0.0, -2.0, 0.0),
        ],
        1.0,
        0.0,
    );
    if let Some(radius) = radius {
        scene.diffraction_edges.push(DiffractionEdge {
            id: 1,
            start: vec3(0.0, -2.0, 0.0),
            end: vec3(0.0, 2.0, 0.0),
            // The mesh is a zero-thickness screen extending toward -Z.
            // Its exterior air angle is 360 degrees, opening toward +Z.
            bisector_dir: Vec3::Z,
            edge_angle_radians: std::f32::consts::TAU,
            diffraction_radius: radius,
        });
    }
    scene
}

fn wall_scene(vertices: Vec<Vec3>, absorption: f32, roughness: f32) -> SceneDescription {
    SceneDescription {
        meshes: vec![MeshAsset {
            id: 1,
            vertices,
            indices: Vec::new(),
        }],
        materials: vec![Material {
            id: 1,
            absorption: [absorption; 8],
            scattering: [0.0; 8],
            transmission: [0.0; 8],
            transmission_phase: [0.0; 8],
            reflection_phase: [0.0; 8],
            roughness,
        }],
        objects: vec![SceneObject {
            id: 1,
            mesh_id: 1,
            material_id: 1,
            transform: Mat4::IDENTITY,
            active: true,
        }],
        diffraction_edges: Vec::new(),
    }
}

fn channel_sum(ir: &IrSnapshot) -> f32 {
    ir.samples.iter().map(|sample| sample.left.abs()).sum()
}

fn channel_energy(ir: &IrSnapshot) -> f32 {
    ir.samples
        .iter()
        .map(|sample| sample.left * sample.left)
        .sum()
}

fn signed_channel_sum(ir: &IrSnapshot) -> f32 {
    ir.samples.iter().map(|sample| sample.left).sum()
}

/// IR sample nearest the arrival time of a path of the given length.
fn nearest_arrival_sample(path_length: f32) -> usize {
    (path_length / 343.0 * SAMPLE_RATE as f32).round() as usize
}

fn nonzero_samples(ir: &IrSnapshot) -> usize {
    ir.samples
        .iter()
        .filter(|sample| sample.left != 0.0)
        .count()
}

fn require(condition: bool, message: &str) -> SoundResult<()> {
    if condition {
        Ok(())
    } else {
        Err(SoundError::invalid_state(message))
    }
}

fn require_relative_close(a: f32, b: f32, tolerance: f32, message: &str) -> SoundResult<()> {
    let scale = a.abs().max(b.abs()).max(1.0e-9);
    require((a - b).abs() / scale <= tolerance, message)
}

#[cfg(test)]
mod reflection_tests {
    use super::*;

    #[test]
    fn diffraction_fixture_edge_matches_the_screen_mesh() {
        let scene = diffraction_scene(Some(0.45));
        let edge = &scene.diffraction_edges[0];
        let vertices = &scene.meshes[0].vertices;
        let wall_center = vertices.iter().copied().sum::<Vec3>() / vertices.len() as f32;
        let edge_center = (edge.start + edge.end) * 0.5;
        assert!(
            (edge.edge_angle_radians - std::f32::consts::TAU).abs() < 1.0e-6,
            "a single thin screen has a 360-degree exterior air wedge"
        );
        assert!(
            (wall_center - edge_center)
                .normalize()
                .dot(edge.bisector_dir)
                < -0.999,
            "the exterior bisector must point away from the physical screen"
        );
    }

    #[test]
    #[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
    fn smooth_reflection_pressure_and_reciprocity() -> SoundResult<()> {
        validate_reflection(&VkBackend::new()?)
    }

    #[test]
    #[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
    fn short_direct_smoke() -> SoundResult<()> {
        let gpu = VkBackend::new()?;
        let mut settings = config(64, 0);
        settings.sound.ir_num_samples = 2_048;
        let query = AcousticQuery {
            query_id: 0,
            source: PointSource::new(Vec3::ZERO),
            listener: ListenerPose::new(Vec3::X, -Vec3::Z, Vec3::Y),
        };
        let ir = trace(&gpu, empty_scene(), settings, query)?;
        require(
            (signed_channel_sum(&ir) - 1.0).abs() < 1.0e-5,
            "short direct IR must preserve 1/d pressure",
        )?;
        require(
            nonzero_samples(&ir) == 1 && ir.samples[nearest_arrival_sample(1.0)].left > 0.0,
            "short direct IR must arrive at the sample nearest its travel time",
        )
    }

    #[test]
    #[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
    fn flat_proxies_are_invisible() -> SoundResult<()> {
        // A flat (PI) wedge has no shadow, so its strip must not diffract,
        // cost a reflection or hide the direct path: the IR must be identical.
        let gpu = VkBackend::new()?;
        let mut scene = reflection_scene();
        let mut settings = config(65_536, 2);
        settings.sound.ir_num_samples = 2_048;
        let query = AcousticQuery {
            query_id: 0,
            source: PointSource::new(vec3(1.0, 1.0, 0.0)),
            listener: ListenerPose::new(vec3(1.0, 1.0, 1.0), -Vec3::X, Vec3::Y),
        };
        let reference = trace(&gpu, scene.clone(), settings, query)?;
        scene.diffraction_edges.push(DiffractionEdge {
            id: 1,
            start: vec3(1.5, 0.0, -20.0),
            end: vec3(1.5, 0.0, 20.0),
            bisector_dir: Vec3::Y,
            edge_angle_radians: std::f32::consts::PI,
            diffraction_radius: 4.0,
        });
        let with_proxy = trace(&gpu, scene, settings, query)?;
        // Float atomics add in a varying order, so allow rounding differences.
        let difference: f32 = reference
            .samples
            .iter()
            .zip(&with_proxy.samples)
            .map(|(a, b)| (a.left - b.left).abs() + (a.right - b.right).abs())
            .sum();
        println!(
            "flat proxy difference {difference}, reference {}",
            channel_sum(&reference)
        );
        require(
            difference <= 1.0e-5 * channel_sum(&reference),
            "a flat proxy must leave the IR unchanged",
        )
    }
}
