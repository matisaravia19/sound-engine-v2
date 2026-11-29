use super::*;

const RATE: u32 = 48_000;

fn histogram(samples: usize) -> Vec<f32> {
    vec![0.0; samples * ENERGY_VALUES_PER_SAMPLE]
}

fn deposit(energy: &mut [f32], sample: usize, kind: usize, bands: &[usize], value: f32) {
    for &band in bands {
        energy[energy_index(sample, 0, kind, band)] += value;
    }
}

fn all_bands() -> Vec<usize> {
    (0..BAND_COUNT).collect()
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

/// Energy of `signal` near `frequency`, from a direct DFT at that frequency.
fn spectral_magnitude(signal: &[f32], frequency: f32) -> f32 {
    let (real, imaginary) = spectrum(signal, frequency);
    real.hypot(imaginary) as f32
}

/// Phase in radians of `signal` at `frequency`.
fn spectral_phase(signal: &[f32], frequency: f32) -> f64 {
    let (real, imaginary) = spectrum(signal, frequency);
    imaginary.atan2(real)
}

#[test]
fn equal_band_energies_become_a_single_impulse() {
    let mut energy = histogram(256);
    deposit(&mut energy, 100, ENERGY_COHERENT, &all_bands(), 0.25);
    let ir = synthesize(&energy, 256, RATE);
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
fn coherent_energy_spread_within_a_band_period_counts_as_one_arrival() {
    // 1 kHz groups span 6 samples at 48 kHz. Spreading one arrival over three
    // adjacent samples must not raise its amplitude by sqrt(3).
    let band = 4;
    let mut energy = histogram(512);
    for sample in [200, 201, 202] {
        deposit(&mut energy, sample, ENERGY_COHERENT, &[band], 1.0 / 3.0);
    }
    let spread = synthesize(&energy, 512, RATE);
    let mut single = histogram(512);
    deposit(&mut single, 201, ENERGY_COHERENT, &[band], 1.0);
    let single = synthesize(&single, 512, RATE);
    for (a, b) in spread.iter().zip(&single) {
        assert!((a.left - b.left).abs() < 1.0e-6);
    }
}

#[test]
fn separate_arrivals_stay_separate_impulses() {
    let mut energy = histogram(4_096);
    deposit(&mut energy, 100, ENERGY_COHERENT, &all_bands(), 1.0);
    deposit(&mut energy, 3_000, ENERGY_COHERENT, &all_bands(), 0.25);
    let ir = synthesize(&energy, 4_096, RATE);
    assert!((ir[100].left - 1.0).abs() < 1.0e-5);
    assert!((ir[3_000].left - 0.5).abs() < 1.0e-5);
}

#[test]
fn diffuse_energy_keeps_its_total_energy() {
    let mut energy = histogram(2_048);
    for sample in 0..2_048 {
        deposit(&mut energy, sample, ENERGY_DIFFUSE, &all_bands(), 1.0e-3);
    }
    let ir = synthesize(&energy, 2_048, RATE);
    let total: f32 = ir.iter().map(|sample| sample.left * sample.left).sum();
    assert!((total - 2.048).abs() < 1.0e-3, "total energy {total}");
    let positive = ir.iter().filter(|sample| sample.left > 0.0).count();
    assert!(
        (900..1_150).contains(&positive),
        "{positive} positive samples"
    );
}

#[test]
fn single_band_energy_stays_in_its_band() {
    let mut energy = histogram(8_192);
    deposit(&mut energy, 4_000, ENERGY_COHERENT, &[4], 1.0);
    let ir: Vec<f32> = synthesize(&energy, 8_192, RATE)
        .iter()
        .map(|sample| sample.left)
        .collect();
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

/// One coherent arrival of unit energy in `bands` at `phase` radians.
fn phased_arrival(samples: usize, sample: usize, bands: &[usize], phase: f32) -> Vec<f32> {
    let mut energy = histogram(samples);
    deposit(&mut energy, sample, ENERGY_COHERENT, bands, 1.0);
    deposit(&mut energy, sample, ENERGY_COHERENT_COS, bands, phase.cos());
    deposit(&mut energy, sample, ENERGY_COHERENT_SIN, bands, phase.sin());
    synthesize(&energy, samples, RATE)
        .iter()
        .map(|sample| sample.left)
        .collect()
}

#[test]
fn a_half_cycle_phase_inverts_the_arrival() {
    let ir = phased_arrival(256, 100, &all_bands(), std::f32::consts::PI);
    for (index, value) in ir.iter().enumerate() {
        let expected = if index == 100 {
            -1.0
        } else {
            0.0
        };
        assert!((value - expected).abs() < 1.0e-5, "sample {index}: {value}");
    }
}

#[test]
fn a_quarter_cycle_phase_keeps_band_energy_in_quadrature() {
    // A 90-degree lag at 1 kHz: same band magnitude, orthogonal waveform.
    let band = &[4];
    let reference = phased_arrival(8_192, 4_000, band, 0.0);
    let shifted = phased_arrival(8_192, 4_000, band, -std::f32::consts::FRAC_PI_2);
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
    let ir = synthesize(&histogram(64), 64, RATE);
    assert!(
        ir.iter()
            .all(|sample| sample.left == 0.0 && sample.right == 0.0)
    );
}
