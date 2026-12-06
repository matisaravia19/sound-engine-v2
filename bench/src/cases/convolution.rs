//! The GPU convolver, against direct convolution computed in `f64`.

use crate::analysis::relative_l2;
use crate::case::{Case, Context, Measurement};
use sound_engine::acoustics::IrSample;
use sound_engine::auralization::convolver::ImpulseResponse;
use sound_engine::auralization::{AuralizationEngine, PlaySoundRequest, SoundAsset};
use sound_engine::core::config::{AuralizationConfig, OutputChannels, SoundConfig};
use sound_engine::core::error::SoundResult;
use sound_engine::scene::BAND_CENTERS_HZ;
use std::f64::consts::TAU;
use std::sync::Arc;

const SAMPLE_RATE: u32 = 48_000;
const BLOCK: usize = 1_024;
/// FFT convolution in `f32` agrees with the exact sum to about 1e-6.
const TOLERANCE: f64 = 1.0e-4;

pub(super) fn cases() -> Vec<Case> {
    vec![
        case("two-tap-sines", two_tap_sines),
        case("random-stereo-fir", random_stereo_fir),
        case("ir-update-continuity", ir_update_continuity),
    ]
}

fn case(name: &str, run: fn(&Context) -> SoundResult<Vec<Measurement>>) -> Case {
    Case {
        name: name.into(),
        group: "convolution",
        seeded: false,
        run: Box::new(run),
        scene: None,
    }
}

fn engine(
    context: &Context,
    channels: OutputChannels,
    ir_samples: usize,
) -> SoundResult<AuralizationEngine> {
    AuralizationEngine::new(
        context.gpu.clone(),
        SoundConfig {
            output_channels: channels,
            sample_rate: SAMPLE_RATE,
            ir_num_samples: ir_samples as u32,
        },
        AuralizationConfig {
            block_size: BLOCK,
        },
    )
}

/// Plays `input` through `ir` for `blocks` blocks and returns each channel.
fn render(
    engine: &mut AuralizationEngine,
    ir: Arc<ImpulseResponse>,
    input: Vec<f32>,
    channels: usize,
    blocks: usize,
) -> SoundResult<Vec<Vec<f32>>> {
    let sound = engine.insert_sound(SoundAsset::from_mono_samples(SAMPLE_RATE, input)?)?;
    let voice = engine.play_sound(PlaySoundRequest::new(sound, ir))?;
    let mut output = vec![0.0; BLOCK * channels];
    let mut rendered = vec![Vec::with_capacity(BLOCK * blocks); channels];
    for _ in 0..blocks {
        engine.render_block(&mut output)?;
        for frame in output.chunks_exact(channels) {
            for (channel, &sample) in rendered.iter_mut().zip(frame) {
                channel.push(sample);
            }
        }
    }
    engine.stop_voice(voice);
    Ok(rendered)
}

/// `input` convolved with `ir` in `f64`, truncated to `length` samples.
fn convolve(input: &[f32], ir: &[f32], length: usize) -> Vec<f32> {
    (0..length)
        .map(|n| {
            ir.iter()
                .enumerate()
                .take(n + 1)
                .filter(|(_, tap)| **tap != 0.0)
                .filter_map(|(k, &tap)| input.get(n - k).map(|&x| f64::from(tap) * f64::from(x)))
                .sum::<f64>() as f32
        })
        .collect()
}

fn sine(frequency: f64, samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|n| (TAU * frequency * n as f64 / f64::from(SAMPLE_RATE)).sin() as f32)
        .collect()
}

/// Two equal taps 24 samples apart, half a period at 1 kHz: the output is
/// the two delayed sines, which cancel at 1 kHz.
fn two_tap_sines(context: &Context) -> SoundResult<Vec<Measurement>> {
    const IR_SAMPLES: usize = 16_384;
    const BLOCKS: usize = 8;
    let mut engine = engine(context, OutputChannels::Mono, IR_SAMPLES)?;
    let mut taps = vec![0.0; IR_SAMPLES];
    taps[128] = 1.0;
    taps[152] = 1.0;
    let ir = engine.prepare_impulse_response(
        &taps
            .iter()
            .map(|&left| IrSample {
                left,
                right: 0.0,
            })
            .collect::<Vec<_>>(),
    )?;
    let mut measurements = Vec::new();
    for frequency in BAND_CENTERS_HZ.into_iter().skip(1) {
        let input = sine(f64::from(frequency), BLOCK * BLOCKS);
        let exact = convolve(&input, &taps, input.len());
        let output = render(&mut engine, ir.clone(), input, 1, BLOCKS)?;
        measurements.push(Measurement::at_most(
            format!("relative L2 {frequency} Hz"),
            "",
            relative_l2(&output[0], &exact),
            TOLERANCE,
        ));
    }
    Ok(measurements)
}

/// Different decaying noise filters per ear on a noise input.
fn random_stereo_fir(context: &Context) -> SoundResult<Vec<Measurement>> {
    const IR_SAMPLES: usize = 8_192;
    const BLOCKS: usize = 12;
    let mut random = Lcg(0x5eed);
    let mut filter = |decay: f64| -> Vec<f32> {
        (0..IR_SAMPLES)
            .map(|n| (random.next() * (-(n as f64) / decay).exp()) as f32)
            .collect()
    };
    let (left, right) = (filter(1_500.0), filter(3_000.0));
    let input: Vec<f32> = (0..BLOCK * BLOCKS).map(|_| random.next() as f32).collect();
    let mut engine = engine(context, OutputChannels::Stereo, IR_SAMPLES)?;
    let samples: Vec<IrSample> = left
        .iter()
        .zip(&right)
        .map(|(&left, &right)| IrSample {
            left,
            right,
        })
        .collect();
    let ir = engine.prepare_impulse_response(&samples)?;
    let output = render(&mut engine, ir, input.clone(), 2, BLOCKS)?;
    Ok([("left", &left), ("right", &right)]
        .into_iter()
        .zip(&output)
        .map(|((label, filter), output)| {
            let exact = convolve(&input, filter, output.len());
            Measurement::at_most(
                format!("relative L2 {label}"),
                "",
                relative_l2(output, &exact),
                TOLERANCE,
            )
        })
        .collect())
}

/// Replacing a voice's IR with an identical one, twice within one
/// transition, must leave a steady sine unchanged.
fn ir_update_continuity(context: &Context) -> SoundResult<Vec<Measurement>> {
    const IR_SAMPLES: usize = 8_192;
    const DELAY: usize = 3 * BLOCK;
    const WARM: usize = 8;
    const CHECKED: usize = 8;
    let mut engine = engine(context, OutputChannels::Mono, IR_SAMPLES)?;
    let mut taps = vec![IrSample::zero(); IR_SAMPLES];
    taps[DELAY].left = 1.0;
    let original = engine.prepare_impulse_response(&taps)?;
    let replacement = engine.prepare_impulse_response(&taps)?;
    let coalesced = engine.prepare_impulse_response(&taps)?;
    let input = sine(750.0, BLOCK * (WARM + CHECKED + 2));
    let sound = engine.insert_sound(SoundAsset::from_mono_samples(SAMPLE_RATE, input.clone())?)?;
    let voice = engine.play_sound(PlaySoundRequest::new(sound, original))?;
    let mut output = vec![0.0; BLOCK];
    for _ in 0..WARM {
        engine.render_block(&mut output)?;
    }
    engine.update_voice_impulse_response(voice, replacement)?;
    let mut worst = 0.0_f64;
    for block in 0..CHECKED {
        if block == 2 {
            engine.update_voice_impulse_response(voice, coalesced.clone())?;
        }
        engine.render_block(&mut output)?;
        let start = (WARM + block) * BLOCK - DELAY;
        worst = worst.max(relative_l2(&output, &input[start..start + BLOCK]));
    }
    Ok(vec![Measurement::at_most(
        "max relative L2 per block",
        "",
        worst,
        TOLERANCE,
    )])
}

/// A small deterministic generator of uniform values in `[-1, 1)`.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
    }
}
