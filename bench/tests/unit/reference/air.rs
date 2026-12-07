use super::*;
use sound_engine::core::units::AIR_ATTENUATION_DB_PER_KM;
use sound_engine::scene::BAND_CENTERS_HZ;

#[test]
fn attenuation_matches_the_iso_9613_2_table() {
    // ISO 9613-2 Table 2, in dB/km at 101.325 kPa, octaves 63 Hz to 8 kHz.
    let rows = [
        (10.0, 70.0, [0.1, 0.4, 1.0, 1.9, 3.7, 9.7, 32.8, 117.0]),
        (20.0, 70.0, [0.1, 0.3, 1.1, 2.8, 5.0, 9.0, 22.9, 76.6]),
        (15.0, 50.0, [0.1, 0.5, 1.2, 2.2, 4.2, 10.8, 36.2, 129.0]),
    ];
    let octaves = [63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];
    for (celsius, humidity, expected) in rows {
        for (frequency, table) in octaves.into_iter().zip(expected) {
            let computed = attenuation_db_per_meter(frequency, celsius, humidity, 101.325) * 1000.0;
            // The table is rounded to one decimal or three digits.
            assert!(
                (computed - table).abs() <= 0.05_f64.max(0.02 * table),
                "{celsius} C {humidity}% {frequency} Hz: {computed} vs {table}"
            );
        }
    }
}

#[test]
fn the_engine_table_is_standard_air_at_the_octave_centres() {
    for (center, table) in BAND_CENTERS_HZ.into_iter().zip(AIR_ATTENUATION_DB_PER_KM) {
        let exact = standard_db_per_meter(f64::from(center)) * 1000.0;
        // The table keeps four significant digits.
        assert!(
            (f64::from(table) / exact - 1.0).abs() < 5.0e-4,
            "{center} Hz: {table} vs {exact}"
        );
    }
}
