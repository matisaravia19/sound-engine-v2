use super::bands::{BandResponse, BandRows, TracedBands};
use super::spatial::ValidatedAcousticQuery;
use super::synthesis::GpuSynthesis;
use crate::acoustics::{AcousticPipelineConfig, AcousticQuery, GpuIrSnapshot, IrSnapshot};
use crate::core::config::OutputChannels;
use crate::core::error::SoundResult;
use crate::core::units::{AIR_ATTENUATION_DB_PER_KM, SPEED_OF_SOUND_METERS_PER_SECOND};
use crate::gpu::backend::VkBackend;
use crate::gpu::compute::BufferBarrierSpec;
use crate::gpu::memory::BufferHandle;
use crate::gpu::rt::{
    OwnedRtPipeline, RtDescriptorBindingSpec, RtDescriptorWrite, RtPipelineSpec,
    RtPushConstantSpec, RtShaderGroupSpec, RtTraceSpec,
};
use crate::gpu::shader::{ShaderDefine, ShaderStage};
use crate::scene::SceneManager;
use std::mem::size_of;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

const SHADER_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/acoustics/shaders");

/// Listener rays per GPU submission. A trace is split into slices of this
/// many rays so that other work on the single queue waits for one slice
/// (about a millisecond) rather than the whole trace. The audio convolution
/// submits a few times per voice and block, so each wait counts: in CR4 with
/// five voices, slices of 65,536 rays let a block take 62 ms of its 64 ms
/// queue, 16,384 rays 42 ms, for builds about 12 ms longer (86 ms).
const RAYS_PER_SLICE: u32 = 16_384;

/// Listener-originated acoustic path tracer that builds a pressure IR from
/// traced signed band amplitudes.
///
/// The ray-generation invocation owns all path state and deposits signed
/// band amplitudes into a GPU band table, which the GPU then synthesizes
/// into the pressure IR (see `synthesis.rs`). The RT pipeline has recursion
/// depth one because hit shaders only report compact traversal results.
/// Scenes own their traversal structures, so queries can share this pipeline
/// without retaining or rebuilding another scene's geometry.
pub struct AcousticPipeline {
    config: AcousticPipelineConfig,
    /// Bands the shaders were compiled for, from `config.tracing.band_count`.
    bands: TracedBands,
    listener_pipeline: OwnedRtPipeline,
    /// Band table and synthesis, reserved by one IR build at a time: the
    /// table is reused from the trace until the IR is copied out.
    synthesis: Mutex<GpuSynthesis>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
struct ListenerTracePushConstants {
    source_position: [f32; 3],
    /// Keeps `listener_position` at the shader's 16-byte offset.
    _pad_source: f32,
    listener_position: [f32; 3],
    speed_of_sound: f32,
    listener_right: [f32; 3],
    maximum_path_length: f32,
    listener_ray_count: u32,
    max_bounces: u32,
    sample_rate: u32,
    sample_count: u32,
    output_channels: u32,
    sampling_seed: u32,
    minimum_throughput: f32,
    head_radius_meters: f32,
    max_ild_db: f32,
    /// Index of the first listener ray in this dispatch (see `RAYS_PER_SLICE`).
    ray_offset: u32,
    /// Complex values per band row of the table (`BandRows`).
    row_length: u32,
    /// One when the scene has diffraction edges: mirror reflections are then
    /// sharp, and the edges supply what reaches past a surface's border.
    sharp_mirrors: u32,
    /// Energy absorption of air per meter for each traced band; zero for
    /// lossless air and in the slots past the band count.
    air_absorption: [f32; crate::scene::BAND_COUNT],
}

impl AcousticPipeline {
    /// Rejects a foreign backend even when a caller can satisfy its query from a cache.
    pub(crate) fn validate_backend(&self, gpu: &VkBackend) -> SoundResult<()> {
        self.listener_pipeline.validate_context(gpu.rt())
    }

    /// Creates the listener-originated RT pipeline; each scene owns its traversal geometry.
    pub fn new(gpu: &VkBackend, config: AcousticPipelineConfig) -> SoundResult<Self> {
        config.validate()?;
        let bands = TracedBands::new(config.tracing.band_count)?;

        // Every stage sees the band count: paths and payloads are sized by it.
        let defines = [ShaderDefine::new("TRACED_BAND_COUNT", bands.count())];
        let load = |stage, file| load_shader(gpu, stage, file, &defines);
        let raygen = load(ShaderStage::RayGeneration, "path.rgen.glsl")?;
        let continuation_miss = load(ShaderStage::RayMiss, "path.rmiss.glsl")?;
        let visibility_miss = load(ShaderStage::RayMiss, "visibility.rmiss.glsl")?;
        let surface_closest_hit = load(ShaderStage::RayClosestHit, "path_surface.rchit.glsl")?;
        let diffraction_closest_hit = load(ShaderStage::RayClosestHit, "path_strip.rchit.glsl")?;
        let diffraction_intersection = load(ShaderStage::RayIntersection, "strip.rint.glsl")?;
        let visibility_any_hit = load(ShaderStage::RayAnyHit, "visibility.rahit.glsl")?;

        let listener_pipeline = gpu.rt().create_pipeline(RtPipelineSpec {
            shaders: vec![
                raygen,
                continuation_miss,
                visibility_miss,
                surface_closest_hit,
                diffraction_closest_hit,
                diffraction_intersection,
                visibility_any_hit,
            ],
            // Hit records: 0 = surface, 1 = diffraction strip; scene instances
            // select them through their SBT offsets. Visibility rays skip
            // closest-hit shaders: they use the surface any-hit, which
            // continuation rays skip by forcing opacity, and miss record 1.
            groups: vec![
                RtShaderGroupSpec::Raygen {
                    shader: 0,
                },
                RtShaderGroupSpec::Miss {
                    shader: 1,
                },
                RtShaderGroupSpec::Miss {
                    shader: 2,
                },
                RtShaderGroupSpec::TrianglesHit {
                    closest_hit_shader: 3,
                    any_hit_shader: Some(6),
                },
                RtShaderGroupSpec::ProceduralHit {
                    closest_hit_shader: 4,
                    intersection_shader: 5,
                },
            ],
            // The compact descriptor set contains only traversal state, the
            // band table, and immutable scene lookup tables. There is no
            // per-ray hit or contribution storage.
            descriptor_bindings: vec![
                RtDescriptorBindingSpec::acceleration_structure(0),
                RtDescriptorBindingSpec::storage_buffer(1),
                RtDescriptorBindingSpec::storage_buffer(2),
                RtDescriptorBindingSpec::storage_buffer(3),
                RtDescriptorBindingSpec::storage_buffer(4),
            ],
            push_constant_ranges: vec![RtPushConstantSpec::new(
                0,
                size_of::<ListenerTracePushConstants>() as u32,
            )],
            max_ray_recursion_depth: 1,
            // Constant 0: capacity of each invocation's list of waiting path
            // branches. Branches run newest first, and each interaction sets
            // aside at most two (passing through and scattering at a surface,
            // going straight and a second bent piece at an edge strip), so
            // the list never holds more than two per interaction of one chain.
            specialization_constants: vec![(2 * config.tracing.max_bounces).max(1)],
        })?;
        let listener_pipeline = gpu.rt_context().own_pipeline(listener_pipeline);
        let rows = BandRows::new(
            bands,
            config.sound.ir_num_samples as usize,
            config.sound.sample_rate,
        );
        let synthesis = GpuSynthesis::new(gpu, rows, config.sound.sample_rate)?;
        Ok(Self {
            config,
            bands,
            listener_pipeline,
            synthesis: Mutex::new(synthesis),
        })
    }

    /// Builds one CPU-resident impulse response for a source/listener query.
    pub fn build_ir(
        &self,
        gpu: &VkBackend,
        scene: &mut SceneManager,
        query: AcousticQuery,
    ) -> SoundResult<IrSnapshot> {
        let gpu_ir = self.build_ir_gpu(gpu, scene, query)?;
        gpu_ir.download(gpu)
    }

    /// Builds one GPU-resident time-domain pressure IR.
    ///
    /// The IR is synthesized on the GPU from the traced band amplitudes, so
    /// it never leaves the device before convolution.
    pub fn build_ir_gpu(
        &self,
        gpu: &VkBackend,
        scene: &mut SceneManager,
        query: AcousticQuery,
    ) -> SoundResult<GpuIrSnapshot> {
        self.build_validated_ir_gpu(gpu, scene, query.canonicalized()?)
    }

    /// Traces a query already validated for cache lookup, preserving its exact basis.
    pub(super) fn build_validated_ir_gpu(
        &self,
        gpu: &VkBackend,
        scene: &mut SceneManager,
        validated_query: ValidatedAcousticQuery,
    ) -> SoundResult<GpuIrSnapshot> {
        self.validate_backend(gpu)?;
        let mut synthesis = self.lock_synthesis()?;
        self.trace_into(
            gpu,
            scene,
            &validated_query,
            synthesis.band_table(),
            synthesis.rows(),
        )?;
        let started = std::time::Instant::now();
        let ir_buffer = Arc::new(synthesis.synthesize(gpu)?);
        drop(synthesis);
        if std::env::var_os("SOUND_ENGINE_TRACE_PROFILE").is_some() {
            eprintln!(
                "Synthesis: {:.3} ms",
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        let gpu_scene = scene.sync_gpu_if_needed(gpu)?;
        GpuIrSnapshot::from_validated_query(
            ir_buffer,
            self.config.sound.sample_rate,
            self.config.sound.ir_num_samples,
            gpu_scene.version(),
            validated_query,
        )
    }

    /// Traces one query and returns its band amplitudes instead of an IR.
    ///
    /// A diagnostic: it shows what each arrival carried in each band before
    /// synthesis blends the bands, so the tracer can be checked against
    /// exact solutions arrival by arrival.
    pub fn trace_bands(
        &self,
        gpu: &VkBackend,
        scene: &mut SceneManager,
        query: AcousticQuery,
    ) -> SoundResult<BandResponse> {
        let query = query.canonicalized()?;
        self.validate_backend(gpu)?;
        let synthesis = self.lock_synthesis()?;
        let rows = synthesis.rows();
        self.trace_into(gpu, scene, &query, synthesis.band_table(), rows)?;
        let mut values = vec![0.0_f32; rows.value_count()];
        gpu.memory()
            .download_typed(synthesis.band_table(), &mut values)?;
        Ok(BandResponse::from_values(rows, values))
    }

    fn lock_synthesis(&self) -> SoundResult<std::sync::MutexGuard<'_, GpuSynthesis>> {
        self.synthesis.lock().map_err(|_| {
            crate::core::error::SoundError::poisoned_lock("Synthesis lock is poisoned")
        })
    }

    /// Clears `table` and traces a validated query into it, laid out as `rows`.
    fn trace_into(
        &self,
        gpu: &VkBackend,
        scene: &mut SceneManager,
        validated_query: &ValidatedAcousticQuery,
        table: &BufferHandle,
        rows: BandRows,
    ) -> SoundResult<()> {
        let query = validated_query.as_query();
        let ray_count = if self.config.tracing.max_bounces == 0 {
            1
        } else {
            self.config.tracing.listener_ray_count
        };

        let profile = std::env::var_os("SOUND_ENGINE_TRACE_PROFILE").is_some();
        let started = std::time::Instant::now();
        let gpu_scene = scene.sync_gpu_if_needed(gpu)?;
        let scene_ms = started.elapsed().as_secs_f64() * 1000.0;

        let mut air_absorption = [0.0; crate::scene::BAND_COUNT];
        if self.config.tracing.air_absorption {
            for (band, absorption) in air_absorption[..self.bands.count()].iter_mut().enumerate() {
                *absorption = air_energy_absorption(self.bands.octaves(band));
            }
        }
        let mut constants = ListenerTracePushConstants {
            source_position: query.source.position.to_array(),
            _pad_source: 0.0,
            listener_position: query.listener.position.to_array(),
            speed_of_sound: SPEED_OF_SOUND_METERS_PER_SECOND,
            listener_right: query.listener.right().to_array(),
            // Paths longer than the IR would arrive after its last sample, so
            // the IR duration also bounds how far a path is traced.
            maximum_path_length: SPEED_OF_SOUND_METERS_PER_SECOND
                * self.config.sound.ir_num_samples as f32
                / self.config.sound.sample_rate as f32,
            listener_ray_count: self.config.tracing.listener_ray_count,
            max_bounces: self.config.tracing.max_bounces,
            sample_rate: self.config.sound.sample_rate,
            sample_count: self.config.sound.ir_num_samples,
            output_channels: output_channels_to_shader(self.config.sound.output_channels),
            sampling_seed: self.config.tracing.sampling_seed,
            minimum_throughput: self.config.tracing.minimum_throughput,
            head_radius_meters: self.config.head_model.head_radius_meters,
            max_ild_db: self.config.head_model.max_ild_db,
            ray_offset: 0,
            row_length: rows.row_length() as u32,
            sharp_mirrors: u32::from(gpu_scene.has_diffraction_edges()),
            air_absorption,
        };
        // The rays go out in slices, each submitted and awaited on its own:
        // the GPU runs one queue in order, so between slices other work, such
        // as the audio convolution, gets its turn instead of waiting for the
        // whole trace. Every slice adds into the same table, so the result
        // does not depend on the slicing.
        let mut slices = 0;
        let mut offset = 0;
        while offset < ray_count {
            let count = (ray_count - offset).min(RAYS_PER_SLICE);
            constants.ray_offset = offset;
            let first = offset == 0;
            let last = offset + count == ray_count;
            // Scene traversal data, pipeline and IR storage are retained until the wait below.
            let submission = unsafe {
                gpu.compute().submit_compute(|command_buffer| {
                    if first {
                        gpu.memory()
                            .record_clear_buffer(command_buffer, table)?;
                        // IR accumulation uses atomic read/modify/write after the transfer fill.
                        gpu.compute().record_buffer_barrier(
                            command_buffer,
                            &BufferBarrierSpec::transfer_write_to_ray_tracing_shader_read_write(
                                table.buffer,
                            ),
                        );
                    }
                    gpu.rt().record_trace(
                        command_buffer,
                        &RtTraceSpec {
                            pipeline_id: self.listener_pipeline.id,
                            descriptor_writes: vec![
                                RtDescriptorWrite::acceleration_structure(0, gpu_scene.tlas_id()),
                                RtDescriptorWrite::storage_buffer(1, table.buffer),
                                RtDescriptorWrite::storage_buffer(
                                    2,
                                    gpu_scene.object_buffer().buffer,
                                ),
                                RtDescriptorWrite::storage_buffer(
                                    3,
                                    gpu_scene.material_buffer().buffer,
                                ),
                                RtDescriptorWrite::storage_buffer(
                                    4,
                                    gpu_scene.diffraction_edge_buffer().buffer,
                                ),
                            ],
                            push_constants: bytemuck::bytes_of(&constants).to_vec(),
                            push_constant_offset: 0,
                            // Ray zero, in the first slice, owns direct
                            // visibility. No other lane contributes when
                            // vertex paths are disabled or silent.
                            dimensions: [count, 1, 1],
                        },
                    )?;
                    // Each submission starts with a full memory barrier, which
                    // orders the slices' atomics. After the last one, make
                    // them visible to synthesis or a download.
                    if last {
                        gpu.compute().record_buffer_barrier(
                            command_buffer,
                            &BufferBarrierSpec::ray_tracing_shader_write_to_compute_or_transfer_read(
                                table.buffer,
                            ),
                        );
                    }
                    Ok(())
                })?
            };
            submission.wait()?;
            offset += count;
            slices += 1;
        }
        if profile {
            let trace_ms = started.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "Trace stages: scene={scene_ms:.3}, rays={:.3}, slices={slices}, count={ray_count}, query={}",
                trace_ms - scene_ms,
                query.query_id,
            );
        }
        Ok(())
    }
}

/// Energy absorption of air per meter over the octaves of one traced band:
/// the mean of their tabulated attenuations, as materials are averaged over
/// merged octaves, converted from decibels per kilometer to the `m` of
/// `exp(-m d)`.
fn air_energy_absorption(octaves: std::ops::Range<usize>) -> f32 {
    let count = octaves.len() as f32;
    let decibels_per_km = AIR_ATTENUATION_DB_PER_KM[octaves].iter().sum::<f32>() / count;
    decibels_per_km / 1000.0 * std::f32::consts::LN_10 / 10.0
}

fn load_shader(
    gpu: &VkBackend,
    stage: ShaderStage,
    file: &str,
    defines: &[ShaderDefine],
) -> SoundResult<crate::gpu::shader::ShaderId> {
    gpu.shaders()
        .load_glsl_file_with_defines(stage, shader_path(file), defines)
}

fn shader_path(file: &str) -> PathBuf {
    PathBuf::from(SHADER_DIR).join(file)
}

fn output_channels_to_shader(output_channels: OutputChannels) -> u32 {
    match output_channels {
        OutputChannels::Mono => 0,
        OutputChannels::Stereo => 1,
    }
}

#[cfg(test)]
#[path = "../../tests/unit/acoustics/pipeline.rs"]
mod tests;
