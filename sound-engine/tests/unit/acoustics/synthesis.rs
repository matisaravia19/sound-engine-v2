use super::super::bands::{AMPLITUDE_IMAGINARY, AMPLITUDE_REAL, BandHistogram, TracedBands};
use super::*;

const RATE: u32 = 48_000;

fn synthesis(gpu: &VkBackend, band_count: u32, samples: usize) -> GpuSynthesis {
    let rows = BandRows::new(TracedBands::new(band_count).unwrap(), samples, RATE);
    GpuSynthesis::new(gpu, rows, RATE).unwrap()
}

/// Adds a complex amplitude of the given magnitude and phase to `bands` of
/// one ear.
fn deposit(
    histogram: &mut BandHistogram,
    sample: usize,
    channel: usize,
    bands: &[usize],
    magnitude: f32,
    phase: f32,
) {
    for &band in bands {
        histogram.add(
            sample,
            channel,
            AMPLITUDE_REAL,
            band,
            magnitude * phase.cos(),
        );
        histogram.add(
            sample,
            channel,
            AMPLITUDE_IMAGINARY,
            band,
            magnitude * phase.sin(),
        );
    }
}

fn all_bands(synthesis: &GpuSynthesis) -> Vec<usize> {
    (0..synthesis.rows().bands().count()).collect()
}

fn left(gpu: &VkBackend, synthesis: &mut GpuSynthesis, histogram: &BandHistogram) -> Vec<f32> {
    synthesis
        .synthesize_histogram(gpu, histogram)
        .unwrap()
        .iter()
        .map(|sample| sample.left)
        .collect()
}

/// Direct DFT of `signal` at `frequency`, as (real, imaginary).
fn spectrum(signal: &[f32], frequency: f32) -> (f64, f64) {
    let (mut real, mut imaginary) = (0.0_f64, 0.0_f64);
    for (index, value) in signal.iter().enumerate() {
        let phase = std::f64::consts::TAU * f64::from(frequency) * index as f64 / f64::from(RATE);
        real += f64::from(*value) * phase.cos();
        imaginary -= f64::from(*value) * phase.sin();
    }
    (real, imaginary)
}

fn spectral_magnitude(signal: &[f32], frequency: f32) -> f32 {
    let (real, imaginary) = spectrum(signal, frequency);
    real.hypot(imaginary) as f32
}

fn spectral_phase(signal: &[f32], frequency: f32) -> f64 {
    let (real, imaginary) = spectrum(signal, frequency);
    imaginary.atan2(real)
}

#[test]
#[ignore = "requires Vulkan; run hardware tests serially"]
fn equal_band_amplitudes_become_a_single_impulse() {
    let gpu = VkBackend::new().unwrap();
    for count in [8, 5, 3, 1] {
        let mut synthesis = synthesis(&gpu, count, 256);
        let mut histogram = BandHistogram::zeroed(synthesis.rows());
        deposit(&mut histogram, 100, 0, &all_bands(&synthesis), 0.5, 0.0);
        let ir = synthesis.synthesize_histogram(&gpu, &histogram).unwrap();
        for (index, sample) in ir.iter().enumerate() {
            let expected = if index == 100 {
                0.5
            } else {
                0.0
            };
            assert!(
                (sample.left - expected).abs() < 1.0e-5,
                "{count} bands, sample {index}: {}",
                sample.left
            );
            assert!(sample.right.abs() < 1.0e-6, "{count} bands, right {index}");
        }
    }
}

#[test]
#[ignore = "requires Vulkan; run hardware tests serially"]
fn arrivals_add_up_linearly() {
    // Arrivals in the same sample add, and a negative one subtracts.
    let gpu = VkBackend::new().unwrap();
    let mut synthesis = synthesis(&gpu, 8, 4_096);
    let bands = all_bands(&synthesis);
    let mut histogram = BandHistogram::zeroed(synthesis.rows());
    deposit(&mut histogram, 100, 0, &bands, 0.3, 0.0);
    deposit(&mut histogram, 100, 0, &bands, 0.2, 0.0);
    deposit(&mut histogram, 3_000, 0, &bands, 0.25, std::f32::consts::PI);
    let ir = left(&gpu, &mut synthesis, &histogram);
    assert!((ir[100] - 0.5).abs() < 1.0e-5, "{}", ir[100]);
    assert!((ir[3_000] + 0.25).abs() < 1.0e-5, "{}", ir[3_000]);
}

#[test]
#[ignore = "requires Vulkan; run hardware tests serially"]
fn single_band_amplitude_stays_in_its_band() {
    let gpu = VkBackend::new().unwrap();
    let mut synthesis = synthesis(&gpu, 8, 8_192);
    let mut histogram = BandHistogram::zeroed(synthesis.rows());
    deposit(&mut histogram, 4_000, 0, &[4], 1.0, 0.0);
    let ir = left(&gpu, &mut synthesis, &histogram);
    // The band filters sum to one but overlap, so they interpolate amplitude
    // between band centres: a lone band peaks at 0.8 - 0.2 = 0.6 at its centre.
    let in_band = spectral_magnitude(&ir, 1_000.0);
    assert!((in_band - 0.6).abs() < 0.05, "1 kHz response {in_band}");
    for outside in [125.0, 8_000.0] {
        assert!(
            spectral_magnitude(&ir, outside) < 0.1 * in_band,
            "{outside} Hz leaks"
        );
    }
}

#[test]
#[ignore = "requires Vulkan; run hardware tests serially"]
fn a_quarter_cycle_phase_keeps_band_magnitude_in_quadrature() {
    // A 90-degree lag at 1 kHz: same band magnitude, orthogonal waveform.
    let gpu = VkBackend::new().unwrap();
    let mut synthesis = synthesis(&gpu, 8, 8_192);
    let mut run = |phase: f32| {
        let mut histogram = BandHistogram::zeroed(synthesis.rows());
        deposit(&mut histogram, 4_000, 0, &[4], 1.0, phase);
        left(&gpu, &mut synthesis, &histogram)
    };
    let reference = run(0.0);
    let shifted = run(-std::f32::consts::FRAC_PI_2);
    let ratio = spectral_magnitude(&shifted, 1_000.0) / spectral_magnitude(&reference, 1_000.0);
    assert!((ratio - 1.0).abs() < 0.02, "magnitude ratio {ratio}");
    let dot: f32 = reference.iter().zip(&shifted).map(|(a, b)| a * b).sum();
    let norm: f32 = reference.iter().map(|a| a * a).sum();
    assert!(dot.abs() < 0.02 * norm, "correlation {}", dot / norm);
    // The phase at the band centre moves by the requested -90 degrees.
    let shift = (spectral_phase(&shifted, 1_000.0) - spectral_phase(&reference, 1_000.0))
        .rem_euclid(std::f64::consts::TAU);
    let expected = 1.5 * std::f64::consts::PI;
    assert!((shift - expected).abs() < 0.03, "phase shift {shift}");
}

#[test]
#[ignore = "requires Vulkan; run hardware tests serially"]
fn empty_table_is_silent() {
    let gpu = VkBackend::new().unwrap();
    let mut synthesis = synthesis(&gpu, 8, 64);
    let histogram = BandHistogram::zeroed(synthesis.rows());
    let ir = synthesis.synthesize_histogram(&gpu, &histogram).unwrap();
    assert!(
        ir.iter()
            .all(|sample| sample.left == 0.0 && sample.right == 0.0)
    );
}

#[test]
#[ignore = "requires Vulkan; run hardware tests serially"]
fn ears_are_synthesized_independently() {
    // Both ears share one packed transform; neither may leak into the other,
    // even for phase-shifted bands, whose spectra are not mirror-symmetric.
    let gpu = VkBackend::new().unwrap();
    let mut synthesis = synthesis(&gpu, 4, 2_048);
    let mut one_ear = |channel: usize| {
        let mut histogram = BandHistogram::zeroed(synthesis.rows());
        deposit(&mut histogram, 500, channel, &[0, 2], 0.7, 1.0);
        deposit(&mut histogram, 900, channel, &[1, 3], 0.4, -2.0);
        synthesis.synthesize_histogram(&gpu, &histogram).unwrap()
    };
    let left_only = one_ear(0);
    let right_only = one_ear(1);
    let peak = left_only.iter().map(|s| s.left.abs()).fold(0.0, f32::max);
    assert!(peak > 0.1);
    for (left, right) in left_only.iter().zip(&right_only) {
        assert!(
            left.right.abs() < 1.0e-5 * peak.max(1.0),
            "right leak {}",
            left.right
        );
        assert!(
            right.left.abs() < 1.0e-5 * peak.max(1.0),
            "left leak {}",
            right.left
        );
        assert!((left.left - right.right).abs() < 1.0e-5, "ears differ");
    }
}

#[test]
#[ignore = "requires Vulkan; run hardware tests serially"]
fn arrivals_at_the_end_do_not_wrap_to_the_start() {
    // A phase-shifted lowest band has the slowest tail, fading as 1 / time
    // both ways. The part past the row wraps to its start; with a row four
    // times as long it does not reach the IR, so the difference between the
    // two is the wrapped part. It must stay negligible next to the arrival.
    let gpu = VkBackend::new().unwrap();
    let samples = 4_096;
    let head = |row_samples: usize| {
        let mut synthesis = synthesis(&gpu, 8, row_samples);
        let mut histogram = BandHistogram::zeroed(synthesis.rows());
        deposit(
            &mut histogram,
            samples - 1,
            0,
            &[0],
            1.0,
            -std::f32::consts::FRAC_PI_2,
        );
        left(&gpu, &mut synthesis, &histogram)[..samples].to_vec()
    };
    let short = head(samples);
    let long = head(4 * samples);
    let wrapped = short
        .iter()
        .zip(&long)
        .map(|(short, long)| (short - long).abs())
        .fold(0.0, f32::max);
    assert!(wrapped < 1.0e-4, "wrapped {wrapped}");
}

#[test]
#[ignore = "requires Vulkan; run hardware tests serially"]
fn ir_lengths_that_are_not_powers_of_two_keep_late_arrivals() {
    let gpu = VkBackend::new().unwrap();
    let samples = 3_001;
    let mut synthesis = synthesis(&gpu, 8, samples);
    let mut histogram = BandHistogram::zeroed(synthesis.rows());
    deposit(
        &mut histogram,
        samples - 1,
        0,
        &all_bands(&synthesis),
        0.5,
        0.0,
    );
    let ir = left(&gpu, &mut synthesis, &histogram);
    assert_eq!(ir.len(), samples);
    assert!(
        (ir[samples - 1] - 0.5).abs() < 1.0e-5,
        "{}",
        ir[samples - 1]
    );
}
