//! Hardware regressions for knife-edge diffraction pressure and mirror/edge paths.

use super::{AcousticPipeline, AcousticPipelineConfig, AcousticQuery};
use crate::core::config::*;
use crate::core::error::SoundResult;
use crate::gpu::backend::VkBackend;
use crate::scene::{
    DiffractionEdge, Material, MeshAsset, SceneDescription, SceneManager, SceneObject,
};
use crate::{ListenerPose, PointSource};
use glam::{Mat4, Vec3, vec3};

/// Speed of sound and reference frequency used by the shader's knife-edge loss.
fn reference_wavelength() -> f64 {
    f64::from(crate::core::units::SPEED_OF_SOUND_METERS_PER_SECOND)
        / f64::from(super::pipeline::DIFFRACTION_REFERENCE_FREQUENCY_HZ)
}

/// ITU-R P.526 knife-edge energy factor; mirrors `knifeEdgeEnergyFactor`.
fn knife_edge_energy_factor(nu: f64) -> f64 {
    if nu <= -0.78 {
        return 1.0;
    }
    let shifted = nu - 0.1;
    let loss_db = 6.9 + 20.0 * ((shifted * shifted + 1.0).sqrt() + shifted).log10();
    10.0_f64.powf(-loss_db / 10.0)
}

/// Summed IR pressure. Deposition kernels preserve each arrival's summed
/// pressure, and separate path sets add linearly.
fn ir_pressure(ir: &super::IrSnapshot) -> f64 {
    ir.samples
        .iter()
        .map(|sample| {
            assert!(sample.left.is_finite());
            f64::from(sample.left)
        })
        .sum()
}

/// One absorbing thin screen in the plane z = 0 covering x >= 0, with its
/// free edge on the y axis. Only the direct path and edge paths carry pressure.
fn half_plane_screen(radius: f32) -> SceneDescription {
    let a = vec3(0.0, -40.0, 0.0);
    let b = vec3(40.0, -40.0, 0.0);
    let c = vec3(40.0, 40.0, 0.0);
    let d = vec3(0.0, 40.0, 0.0);
    SceneDescription {
        meshes: vec![MeshAsset {
            id: 1,
            vertices: vec![a, b, c, a, c, d],
            indices: Vec::new(),
            opaque: true,
        }],
        materials: vec![Material {
            id: 1,
            absorption: 1.0,
            scattering: 0.0,
            roughness: 0.0,
        }],
        objects: vec![SceneObject {
            id: 1,
            mesh_id: 1,
            material_id: 1,
            transform: Mat4::IDENTITY,
            active: true,
        }],
        diffraction_edges: vec![DiffractionEdge {
            id: 1,
            start: d,
            end: a,
            bisector_dir: -Vec3::X,
            edge_angle_radians: std::f32::consts::TAU,
            diffraction_radius: radius,
        }],
    }
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn single_edge_pressure_follows_knife_edge_loss_across_the_shadow_boundary() -> SoundResult<()> {
    let gpu = VkBackend::new()?;
    let config = AcousticPipelineConfig {
        sound: SoundConfig {
            output_channels: OutputChannels::Mono,
            sample_rate: 48_000,
            ir_num_samples: 16_384,
        },
        tracing: AcousticsConfig {
            listener_ray_count: 4_194_304,
            max_bounces: 1,
            maximum_path_length: 200.0,
            minimum_throughput: 0.0,
            sampling_seed: 51,
        },
        binaural: BinauralConfig::default(),
    };
    let pipeline = AcousticPipeline::new(&gpu, config)?;
    let wavelength = reference_wavelength();

    // The source sits 5 m below the edge; the straight line to a listener at
    // x = offset, 5 m above the screen, crosses z = 0 at x = offset / 2.
    // Negative offsets clear the edge (lit), positive ones are blocked.
    let offsets = [-2.0_f32, -0.5, -0.002, 0.002, 0.5, 1.0, 2.0];
    let mut pressures = Vec::new();
    for (index, offset) in offsets.into_iter().enumerate() {
        let mut manager = SceneManager::new();
        manager.load(half_plane_screen(4.0))?;
        let query = AcousticQuery {
            query_id: index as u32,
            source: PointSource::new(vec3(0.0, 0.0, -5.0)),
            listener: ListenerPose::new(vec3(offset, 0.0, 5.0), -Vec3::Z, Vec3::Y),
        };
        let pressure = ir_pressure(&pipeline.build_ir(&gpu, &mut manager, query)?);

        let offset = f64::from(offset);
        let via_edge = 5.0 + (offset * offset + 25.0).sqrt();
        let direct = (offset * offset + 100.0).sqrt();
        let nu = 2.0 * ((via_edge - direct) / wavelength).sqrt();
        // Lit receivers hear the attenuated direct path; shadowed ones hear the
        // edge path, which spreads over its own unfolded length. Pressure uses
        // the square root of the knife-edge energy loss.
        let reference = if offset < 0.0 {
            knife_edge_energy_factor(-nu).sqrt() / direct
        } else {
            knife_edge_energy_factor(nu).sqrt() / via_edge
        };
        let relative_error = pressure / reference - 1.0;
        println!("offset={offset} pressure={pressure} reference={reference} error={relative_error}");
        // Lit values are deterministic; shadow values are Monte Carlo estimates.
        // Lit errors come from f32 detours near the boundary, where delta is
        // below a micrometer; shadow errors are Monte Carlo noise and the
        // slightly longer spreading length of off-stationary edge samples.
        let tolerance = if offset < 0.0 { 5e-3 } else { 0.05 };
        assert!(
            relative_error.abs() < tolerance,
            "offset {offset}: relative error {relative_error}"
        );
        pressures.push(pressure);
    }

    // Both sides approach half of the free-field pressure at the boundary.
    let step = pressures[3] / pressures[2] - 1.0;
    assert!(step.abs() < 0.02, "shadow-boundary step {step}");
    Ok(())
}

fn screen_with_listener_side_floor(radius: f32, floor: bool) -> SceneDescription {
    let bottom = if floor {
        0.0
    } else {
        -2.0
    };
    let a = vec3(0.0, bottom, -40.0);
    let b = vec3(0.0, 2.0, -40.0);
    let c = vec3(0.0, 2.0, 40.0);
    let d = vec3(0.0, bottom, 40.0);
    let mut scene = SceneDescription {
        meshes: vec![MeshAsset {
            id: 1,
            vertices: vec![a, b, c, a, c, d],
            indices: Vec::new(),
            opaque: true,
        }],
        materials: vec![Material {
            id: 1,
            absorption: 1.0,
            scattering: 0.0,
            roughness: 0.0,
        }],
        objects: vec![SceneObject {
            id: 1,
            mesh_id: 1,
            material_id: 1,
            transform: Mat4::IDENTITY,
            active: true,
        }],
        diffraction_edges: vec![DiffractionEdge {
            id: 1,
            start: b,
            end: c,
            bisector_dir: Vec3::Y,
            edge_angle_radians: std::f32::consts::TAU,
            diffraction_radius: radius,
        }],
    };

    if floor {
        // Restrict the mirror to the listener side. A source connection from
        // this floor is blocked by the screen, excluding edge-then-floor paths.
        // The floor stops short of the screen: visibility rays skip RAY_EPSILON
        // past their origin, so floor points closer than that to the screen
        // would see through it. The real mirror point lies near x = 2.1.
        let a = vec3(0.05, 0.0, -40.0);
        let b = vec3(40.0, 0.0, -40.0);
        let c = vec3(40.0, 0.0, 40.0);
        let d = vec3(0.05, 0.0, 40.0);
        scene.meshes.push(MeshAsset {
            id: 2,
            vertices: vec![a, b, c, a, c, d],
            indices: Vec::new(),
            opaque: true,
        });
        scene.materials.push(Material {
            id: 2,
            absorption: 0.0,
            scattering: 0.0,
            roughness: 0.0,
        });
        scene.objects.push(SceneObject {
            id: 2,
            mesh_id: 2,
            material_id: 2,
            transform: Mat4::IDENTITY,
            active: true,
        });
    }

    scene
}

#[test]
#[ignore = "requires Vulkan ray tracing; run hardware tests serially"]
fn initial_mirror_then_edge_matches_unfolded_reference() -> SoundResult<()> {
    let gpu = VkBackend::new()?;
    let radii = [0.1, 1.0, 6.0];
    let mut pressures = [[0.0_f64; 3]; 3];

    for seed in [41, 42, 43, 44] {
        for (mode, mode_pressures) in pressures.iter_mut().enumerate() {
            let floor = mode == 0;
            let config = AcousticPipelineConfig {
                sound: SoundConfig {
                    output_channels: OutputChannels::Mono,
                    sample_rate: 48_000,
                    ir_num_samples: 32_768,
                },
                tracing: AcousticsConfig {
                    listener_ray_count: 4_194_304,
                    max_bounces: if floor {
                        2
                    } else {
                        1
                    },
                    maximum_path_length: 200.0,
                    minimum_throughput: 0.0,
                    sampling_seed: seed,
                },
                binaural: BinauralConfig::default(),
            };
            let pipeline = AcousticPipeline::new(&gpu, config)?;

            for (index, radius) in radii.into_iter().enumerate() {
                let mut manager = SceneManager::new();
                manager.load(screen_with_listener_side_floor(radius, floor))?;
                let query = AcousticQuery {
                    query_id: index as u32,
                    source: PointSource::new(vec3(-2.0, 0.5, 0.0)),
                    listener: ListenerPose::new(
                        vec3(
                            3.0,
                            if mode == 2 {
                                -0.8
                            } else {
                                0.8
                            },
                            0.0,
                        ),
                        -Vec3::X,
                        Vec3::Y,
                    ),
                };
                // Pressures of separate path sets add linearly.
                let ir = pipeline.build_ir(&gpu, &mut manager, query)?;
                mode_pressures[index] += ir_pressure(&ir) / 4.0;
            }
        }
    }

    for (index, radius) in radii.into_iter().enumerate() {
        // Unfolding is only the test oracle. The physical scene must discover
        // and validate its real mirror using rays before reaching the edge.
        let reference = pressures[1][index] + pressures[2][index];
        let relative_error = pressures[0][index] / reference - 1.0;
        println!(
            "mirror/edge proxy={radius} floor={} direct={} image={} relative error={relative_error}",
            pressures[0][index], pressures[1][index], pressures[2][index]
        );
        // The mirror point found by the ray is kept when its strip hit moves
        // onto the edge, so the reflected leg is not exactly specular. A
        // specular path is stationary in length, so the error is second order
        // in that displacement and grows with the strip width.
        assert!(relative_error.abs() < 0.02);
    }

    Ok(())
}
