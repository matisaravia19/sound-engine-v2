//! Turns the traced band table into a time-domain pressure IR on the GPU.
//!
//! Every arrival adds its complex pressure per band into the sample of its
//! delay, so the table already is the IR, one complex signal per ear and
//! band. A band value c = |c| e^(j phi) is meant to scale every tone of its
//! arrival by |c| and advance it by phi. In the frequency domain that is a
//! plain product, so synthesis is:
//! 1. A batched forward FFT of every band row. On positive frequencies the
//!    DFT of re + j im is exactly the phase-shifted band; negative ones are
//!    rebuilt as its mirror, which keeps the result real.
//! 2. `band_combine.comp.glsl` weights each band by complementary zero-phase
//!    filters that sum to one at every frequency, so an arrival with equal
//!    amplitude in every band stays a single impulse, and packs both ears as
//!    left + j right.
//! 3. One inverse FFT, whose real and imaginary parts are the two ears.
//!
//! The first `sample_count` samples are copied out as the IR; the padding
//! of [`BandRows`] holds what the blending spreads past either end.

use super::IrSample;
use super::bands::BandRows;
use crate::core::error::{SoundError, SoundResult};
use crate::gpu::StorageBufferWrite;
use crate::gpu::backend::VkBackend;
use crate::gpu::compute::{
    BufferBarrierSpec, ComputeContext, ComputePipelineSpec, DispatchSpec, PipelineId,
    PushConstantSpec,
};
use crate::gpu::memory::BufferHandle;
use crate::gpu::resource::OwnedFence;
use crate::gpu::shader::{ShaderDefine, ShaderStage};
use crate::scene::BAND_COUNT as OCTAVE_COUNT;
use std::sync::Arc;
use vkfft_rs::plan::{DeviceHandles, FFTPlan, FFTPlanBuilder};

const COMBINE_SHADER_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/src/acoustics/shaders/band_combine.comp.glsl"
);

/// Threads per workgroup of the blend shader.
const COMBINE_WORKGROUP: u32 = 256;

/// Mirrors the push constants of `band_combine.comp.glsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
struct CombineConstants {
    row_length: u32,
    /// tan(pi f / sample_rate) of the crossover below each band; infinite
    /// when it is not below Nyquist, which makes that lowpass pass all.
    crossover_tan: [f32; OCTAVE_COUNT],
}

/// GPU synthesis for one band layout: the band table the tracer fills, the
/// FFT plans bound to it, and the blend pipeline.
///
/// The table and the stereo spectrum are reused by every IR, so mutable
/// access reserves them from the trace until the IR is copied out. VkFFT
/// borrows the device, queue and command pool, which the compute context
/// keeps alive; the plans are declared first so they are destroyed before the
/// buffers they are bound to.
pub(crate) struct GpuSynthesis {
    /// Batched forward transform over every band row of `band_table`.
    forward: FFTPlan,
    /// Normalized inverse transform of `stereo`.
    inverse: FFTPlan,
    /// Band rows, filled by the tracer and transformed in place.
    band_table: BufferHandle,
    /// Packed stereo spectrum, then the stereo IR.
    stereo: BufferHandle,
    /// Retained after both plans because VkFFT borrows it for initialization uploads.
    _initialization_fence: OwnedFence,
    rows: BandRows,
    constants: CombineConstants,
    combine_pipeline: PipelineId,
    compute: Arc<ComputeContext>,
}

impl GpuSynthesis {
    /// Builds the plans and pipeline for `rows`, whose bands also fix the
    /// shader's band count.
    pub(crate) fn new(gpu: &VkBackend, rows: BandRows, sample_rate: u32) -> SoundResult<Self> {
        let length = rows.row_length() as u64;
        let complex_bytes = size_of::<[f32; 2]>() as u64;
        let band_table = gpu
            .memory()
            .create_storage_buffer(rows.value_count() as u64 * size_of::<f32>() as u64)?;
        let stereo = gpu.memory().create_storage_buffer(length * complex_bytes)?;
        let initialization_fence = OwnedFence::new(gpu.device_context())?;
        let build = |buffer: &BufferHandle, batches: u64, normalize: bool| {
            gpu.compute().with_queue(|queue, command_pool| {
                let handles = DeviceHandles {
                    physical_device: gpu.device().physical_device,
                    device: gpu.device().device.handle(),
                    queue,
                    command_pool,
                    fence: initialization_fence.handle,
                };
                let builder = FFTPlanBuilder::new(&handles)
                    .with_length(length)
                    .with_batches(batches)
                    .with_buffer(buffer.buffer, buffer.size);
                let builder = if normalize {
                    builder.with_normalization()
                } else {
                    builder
                };
                // VkFFT borrows these handles; this owner keeps the buffer,
                // fence and compute context alive until the plan is dropped,
                // and with_queue serializes the initialization submissions.
                unsafe { builder.build() }.map_err(|error| {
                    SoundError::external(format!("Synthesis FFT plan build failed: {error}"))
                })
            })
        };
        let forward = build(&band_table, rows.row_count() as u64, false)?;
        let inverse = build(&stereo, 1, true)?;

        let bands = rows.bands();
        let mut crossover_tan = [f32::INFINITY; OCTAVE_COUNT];
        for (band, slot) in crossover_tan
            .iter_mut()
            .enumerate()
            .take(bands.count())
            .skip(1)
        {
            let crossover = f64::from(bands.crossover_hz(band));
            if crossover < 0.5 * f64::from(sample_rate) {
                *slot = (std::f64::consts::PI * crossover / f64::from(sample_rate)).tan() as f32;
            }
        }
        let shader_id = gpu.shaders().load_glsl_file_with_defines(
            ShaderStage::Compute,
            COMBINE_SHADER_PATH,
            &[ShaderDefine::new("TRACED_BAND_COUNT", bands.count())],
        )?;
        let combine_pipeline = gpu.compute().create_pipeline(ComputePipelineSpec {
            shader_id,
            storage_buffer_bindings: vec![0, 1],
            push_constant_ranges: vec![PushConstantSpec::new(
                0,
                size_of::<CombineConstants>() as u32,
            )],
        })?;
        Ok(Self {
            forward,
            inverse,
            band_table,
            stereo,
            _initialization_fence: initialization_fence,
            rows,
            constants: CombineConstants {
                row_length: rows.row_length() as u32,
                crossover_tan,
            },
            combine_pipeline,
            compute: gpu.compute_context(),
        })
    }

    /// Layout of the band table.
    pub(crate) fn rows(&self) -> BandRows {
        self.rows
    }

    /// The band table the tracer deposits into, laid out as `rows`.
    pub(crate) fn band_table(&self) -> &BufferHandle {
        &self.band_table
    }

    /// Synthesizes the band table, as the tracer left it, into a new buffer
    /// of `sample_count` [`IrSample`]s. Transforms the table in place.
    pub(crate) fn synthesize(&mut self, gpu: &VkBackend) -> SoundResult<BufferHandle> {
        if !std::ptr::eq(gpu.compute(), self.compute.as_ref()) {
            return Err(SoundError::invalid_argument(
                "Synthesis belongs to a different GPU backend",
            ));
        }
        let ir_bytes = (self.rows.sample_count() * size_of::<IrSample>()) as u64;
        let ir = gpu.memory().create_storage_buffer(ir_bytes)?;
        gpu.compute()
            .submit_compute_and_wait(|command_buffer| unsafe {
                // The submission begins with a full memory barrier, which orders
                // it after the trace. The plans, buffers and pipeline are owned
                // here and outlive this synchronous submission.
                self.forward.append(command_buffer).map_err(|error| {
                    SoundError::external(format!("Band forward FFT launch failed: {error}"))
                })?;
                gpu.compute().record_buffer_barrier(
                    command_buffer,
                    &BufferBarrierSpec::compute_shader_write_to_compute_shader_read_write(
                        self.band_table.buffer,
                    ),
                );
                let groups = (self.constants.row_length / 2 + 1).div_ceil(COMBINE_WORKGROUP);
                gpu.compute().record_dispatch(
                    command_buffer,
                    &DispatchSpec {
                        pipeline_id: self.combine_pipeline,
                        storage_buffers: vec![
                            StorageBufferWrite::new(0, self.band_table.buffer),
                            StorageBufferWrite::new(1, self.stereo.buffer),
                        ],
                        push_constants: bytemuck::bytes_of(&self.constants).to_vec(),
                        push_constant_offset: 0,
                        groups: [groups, 1, 1],
                    },
                )?;
                gpu.compute().record_buffer_barrier(
                    command_buffer,
                    &BufferBarrierSpec::compute_shader_write_to_compute_shader_read_write(
                        self.stereo.buffer,
                    ),
                );
                self.inverse
                    .append_inverse(command_buffer)
                    .map_err(|error| {
                        SoundError::external(format!("Stereo inverse FFT launch failed: {error}"))
                    })?;
                gpu.compute().record_buffer_barrier(
                    command_buffer,
                    &BufferBarrierSpec::compute_shader_write_to_transfer_read(self.stereo.buffer),
                );
                // The first sample_count complex values are the IR, left in the
                // real part and right in the imaginary part: IrSample's layout.
                gpu.memory().record_copy_buffer(
                    command_buffer,
                    &self.stereo,
                    &ir,
                    ir_bytes,
                    Some(BufferBarrierSpec::transfer_write_to_device_read(ir.buffer)),
                )
            })?;
        Ok(ir)
    }

    /// Uploads `histogram` as the band table and synthesizes it, for tests
    /// of synthesis alone.
    #[cfg(test)]
    pub(crate) fn synthesize_histogram(
        &mut self,
        gpu: &VkBackend,
        histogram: &super::bands::BandHistogram,
    ) -> SoundResult<Vec<IrSample>> {
        assert_eq!(histogram.rows(), self.rows);
        gpu.memory()
            .upload_typed(&self.band_table, histogram.values())?;
        let ir = self.synthesize(gpu)?;
        let mut samples = vec![IrSample::zero(); self.rows.sample_count()];
        gpu.memory().download_typed(&ir, &mut samples)?;
        Ok(samples)
    }
}

impl Drop for GpuSynthesis {
    fn drop(&mut self) {
        // Every submission was awaited, so no command buffer still uses it.
        self.compute.release_pipeline(self.combine_pipeline);
    }
}

#[cfg(test)]
#[path = "../../tests/unit/acoustics/synthesis.rs"]
mod tests;
