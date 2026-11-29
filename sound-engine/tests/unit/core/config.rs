use super::*;

#[test]
fn fft_dimensions_reject_zero_and_overflow_before_allocating() {
    let mut sound = SoundConfig {
        output_channels: OutputChannels::Stereo,
        sample_rate: 48_000,
        ir_num_samples: 1024,
    };
    let mut config = AuralizationConfig {
        block_size: 1024,
    };
    assert_eq!(config.fft_size(sound).unwrap(), 2048);
    config.block_size = 0;
    assert!(config.fft_size(sound).is_err());
    config.block_size = usize::MAX;
    assert!(config.fft_size(sound).is_err());
    config.block_size = 1024;
    sound.ir_num_samples = 0;
    assert!(config.fft_size(sound).is_err());
    sound.ir_num_samples = 1024;
    sound.sample_rate = 0;
    assert!(config.fft_size(sound).is_err());
}

#[test]
fn air_attenuation_matches_iso_9613_2_table() {
    // ISO 9613-2 Table 2, in dB/km at 101.325 kPa, octaves 63 Hz to 8 kHz.
    let rows = [
        (10.0, 70.0, [0.1, 0.4, 1.0, 1.9, 3.7, 9.7, 32.8, 117.0]),
        (20.0, 70.0, [0.1, 0.3, 1.1, 2.8, 5.0, 9.0, 22.9, 76.6]),
        (15.0, 50.0, [0.1, 0.5, 1.2, 2.2, 4.2, 10.8, 36.2, 129.0]),
    ];
    let octaves = [63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];
    for (temperature, humidity, expected) in rows {
        let air = AirConditions {
            temperature_celsius: temperature,
            relative_humidity_percent: humidity,
            pressure_kilopascals: 101.325,
        };
        for (frequency, table) in octaves.into_iter().zip(expected) {
            let computed = air.attenuation_db_per_meter(frequency) * 1000.0;
            // The table is rounded to one decimal or three digits.
            assert!(
                (computed - table).abs() <= 0.05_f64.max(0.02 * table),
                "{temperature} C {humidity}% {frequency} Hz: {computed} vs {table}"
            );
        }
    }
}

#[test]
fn energy_absorption_is_the_decibel_attenuation_in_nepers_of_energy() {
    let air = AirConditions::STANDARD;
    let per_band = air.energy_absorption_per_meter();
    for (band, frequency) in crate::scene::BAND_CENTERS_HZ.into_iter().enumerate() {
        let decibels = air.attenuation_db_per_meter(f64::from(frequency));
        let after_one_km = (-f64::from(per_band[band]) * 1000.0).exp();
        assert!(
            (10.0 * after_one_km.log10() + decibels * 1000.0).abs()
                < 1e-3 * decibels.max(1e-3) * 1000.0
        );
    }
}

#[test]
fn air_conditions_outside_the_iso_range_are_rejected() {
    for air in [
        AirConditions {
            temperature_celsius: 60.0,
            ..AirConditions::STANDARD
        },
        AirConditions {
            relative_humidity_percent: 101.0,
            ..AirConditions::STANDARD
        },
        AirConditions {
            pressure_kilopascals: 0.0,
            ..AirConditions::STANDARD
        },
        AirConditions {
            temperature_celsius: f32::NAN,
            ..AirConditions::STANDARD
        },
    ] {
        assert!(air.validate().is_err(), "{air:?}");
    }
    assert!(AirConditions::STANDARD.validate().is_ok());
}
