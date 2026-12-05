use super::*;

const RATE: u32 = 48_000;

fn histogram(samples: usize) -> Vec<f32> {
    vec![0.0; samples * TracedBands::OCTAVES.values_per_sample()]
}

/// Adds a complex amplitude of the given magnitude and phase to `bands`.
fn deposit(amplitude: &mut [f32], sample: usize, bands: &[usize], magnitude: f32, phase: f32) {
    for &band in bands {
        amplitude[TracedBands::OCTAVES.amplitude_index(sample, 0, AMPLITUDE_REAL, band)] +=
            magnitude * phase.cos();
        amplitude[TracedBands::OCTAVES.amplitude_index(sample, 0, AMPLITUDE_IMAGINARY, band)] +=
            magnitude * phase.sin();
    }
}

fn all_bands() -> Vec<usize> {
    (0..TracedBands::OCTAVES.count()).collect()
}

fn left(amplitude: &[f32], samples: usize) -> Vec<f32> {
    synthesize(amplitude, samples, RATE, TracedBands::OCTAVES)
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
fn equal_band_amplitudes_become_a_single_impulse() {
    let mut amplitude = histogram(256);
    deposit(&mut amplitude, 100, &all_bands(), 0.5, 0.0);
    let ir = synthesize(&amplitude, 256, RATE, TracedBands::OCTAVES);
    for (index, sample) in ir.iter().enumerate() {
        let expected = if index == 100 {
            0.5
        } else {
            0.0
        };
        assert!(
            (sample.left - expected).abs() < 1.0e-5,
            "sample {index}: {}",
            sample.left
        );
        assert_eq!(sample.right, 0.0);
    }
}

#[test]
fn arrivals_add_up_linearly() {
    // Arrivals in the same sample add, and a negative one subtracts.
    let mut amplitude = histogram(4_096);
    deposit(&mut amplitude, 100, &all_bands(), 0.3, 0.0);
    deposit(&mut amplitude, 100, &all_bands(), 0.2, 0.0);
    deposit(
        &mut amplitude,
        3_000,
        &all_bands(),
        0.25,
        std::f32::consts::PI,
    );
    let ir = left(&amplitude, 4_096);
    assert!((ir[100] - 0.5).abs() < 1.0e-5, "{}", ir[100]);
    assert!((ir[3_000] + 0.25).abs() < 1.0e-5, "{}", ir[3_000]);
}

#[test]
fn single_band_amplitude_stays_in_its_band() {
    let mut amplitude = histogram(8_192);
    deposit(&mut amplitude, 4_000, &[4], 1.0, 0.0);
    let ir = left(&amplitude, 8_192);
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
fn a_quarter_cycle_phase_keeps_band_magnitude_in_quadrature() {
    // A 90-degree lag at 1 kHz: same band magnitude, orthogonal waveform.
    let reference = {
        let mut amplitude = histogram(8_192);
        deposit(&mut amplitude, 4_000, &[4], 1.0, 0.0);
        left(&amplitude, 8_192)
    };
    let shifted = {
        let mut amplitude = histogram(8_192);
        deposit(
            &mut amplitude,
            4_000,
            &[4],
            1.0,
            -std::f32::consts::FRAC_PI_2,
        );
        left(&amplitude, 8_192)
    };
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
fn empty_histogram_is_silent() {
    let ir = synthesize(&histogram(64), 64, RATE, TracedBands::OCTAVES);
    assert!(
        ir.iter()
            .all(|sample| sample.left == 0.0 && sample.right == 0.0)
    );
}

#[test]
fn equal_amplitudes_in_fewer_bands_also_become_a_single_impulse() {
    for count in [1, 3, 5] {
        let bands = TracedBands::new(count).unwrap();
        let mut amplitude = vec![0.0; 256 * bands.values_per_sample()];
        for band in 0..bands.count() {
            amplitude[bands.amplitude_index(100, 0, AMPLITUDE_REAL, band)] = 0.5;
        }
        let ir = synthesize(&amplitude, 256, RATE, bands);
        for (index, sample) in ir.iter().enumerate() {
            let expected = if index == 100 {
                0.5
            } else {
                0.0
            };
            assert!(
                (sample.left - expected).abs() < 1.0e-4,
                "{count} bands, sample {index}: {}",
                sample.left
            );
        }
    }
}
