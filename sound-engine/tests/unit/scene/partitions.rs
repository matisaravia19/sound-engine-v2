use super::*;

fn energies(material: &Material, band: usize) -> (f64, f64) {
    let (even, odd) = (
        material.even_admittance[band],
        material.odd_admittance[band],
    );
    assert_eq!(even.re, odd.re);
    assert_eq!(even.im, 0.0);
    DiffuseQuadrature::new().energies(f64::from(even.re), f64::from(-odd.im))
}

fn loss_db(tau: f64) -> f64 {
    -10.0 * tau.log10()
}

#[test]
fn quadrature_reproduces_the_limp_panel_average() {
    let quadrature = DiffuseQuadrature::new();
    assert!((quadrature.weights.iter().sum::<f64>() - 1.0).abs() < 1.0e-12);
    // With rigid faces, T = 1 / (1 + j x u) for x = 1 / b, whose diffuse
    // average is ln(1 + x^2) / x^2.
    for x in [1.0_f64, 10.0, 100.0, 1000.0] {
        let exact = (x * x).ln_1p() / (x * x);
        let (absorption, transmission) = quadrature.energies(0.0, 1.0 / x);
        assert!((loss_db(transmission) - loss_db(exact)).abs() < 0.01, "{x}");
        assert!((absorption - transmission).abs() < 1.0e-12);
    }
}

#[test]
fn partition_reproduces_absorption_and_transmission_loss() {
    for loss in [0.5_f32, 3.0, 10.0, 20.0, 35.0, 50.0] {
        let tau = 10f64.powf(-f64::from(loss) / 10.0);
        for absorption in [0.0_f32, 0.05, 0.2, 0.5, 0.8] {
            let partition = Partition {
                absorption: [absorption; BAND_COUNT],
                transmission_loss_db: [loss; BAND_COUNT],
                scattering: [0.1; BAND_COUNT],
            };
            let material = Material::partition(9, &partition);
            let (fitted_absorption, fitted_tau) = energies(&material, 0);
            let wanted = f64::from(absorption).max(tau);
            assert!(
                (loss_db(fitted_tau) - f64::from(loss)).abs() < 0.05,
                "{loss} dB, {absorption}: {}",
                loss_db(fitted_tau)
            );
            // Targets above the reachable peak get the peak.
            if wanted < 0.84 {
                assert!(
                    (fitted_absorption - wanted).abs() < 1.0e-3,
                    "{loss} dB, {absorption}: {fitted_absorption}"
                );
            }
            assert_eq!(material.scattering, [0.1; BAND_COUNT]);
        }
    }
}

#[test]
fn partition_caps_absorption_at_the_peak() {
    let fit = |absorption| {
        let material = Material::partition(
            1,
            &Partition {
                absorption: [absorption; BAND_COUNT],
                transmission_loss_db: [40.0; BAND_COUNT],
                scattering: [0.0; BAND_COUNT],
            },
        );
        energies(&material, 3).0
    };
    let peak = fit(1.0);
    assert!((peak - 0.95).abs() < 0.01, "{peak}");
    assert!(fit(0.9) < peak);
}

#[test]
fn partition_rejects_non_finite_values() {
    let mut partition = Partition {
        absorption: [0.1; BAND_COUNT],
        transmission_loss_db: [30.0; BAND_COUNT],
        scattering: [0.0; BAND_COUNT],
    };
    partition.transmission_loss_db[2] = f32::INFINITY;
    partition.absorption[5] = f32::NAN;
    let material = Material::partition(1, &partition);
    assert!(material.even_admittance[2].re.is_nan());
    assert!(material.even_admittance[5].re.is_nan());
    assert!(material.even_admittance[0].re.is_finite());
}

#[test]
fn presets_reproduce_their_transmission_loss() {
    for (name, preset) in Partition::PRESETS {
        let material = Material::partition(1, &preset);
        for band in 0..BAND_COUNT {
            let (absorption, tau) = energies(&material, band);
            let loss = f64::from(preset.transmission_loss_db[band]);
            assert!((loss_db(tau) - loss).abs() < 0.05, "{name}, band {band}");
            let wanted = f64::from(preset.absorption[band]).max(tau);
            assert!((absorption - wanted).abs() < 1.0e-3, "{name}, band {band}");
        }
    }
}
