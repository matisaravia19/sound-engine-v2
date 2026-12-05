use super::*;

fn groups(count: u32) -> Vec<Range<usize>> {
    let bands = TracedBands::new(count).unwrap();
    (0..bands.count()).map(|band| bands.octaves(band)).collect()
}

#[test]
fn band_counts_outside_one_to_eight_are_rejected() {
    assert!(TracedBands::new(0).is_err());
    assert!(TracedBands::new(9).is_err());
    for count in 1..=8 {
        assert_eq!(TracedBands::new(count).unwrap().count(), count as usize);
    }
}

#[test]
fn neighbouring_octaves_merge_into_contiguous_groups() {
    assert_eq!(
        groups(8),
        (0..8).map(|octave| octave..octave + 1).collect::<Vec<_>>()
    );
    assert_eq!(groups(4), vec![0..2, 2..4, 4..6, 6..8]);
    assert_eq!(groups(3), vec![0..2, 2..5, 5..8]);
    assert_eq!(groups(1), vec![0..8]);
    for count in 1..=8 {
        let groups = groups(count);
        assert_eq!(groups[0].start, 0);
        assert_eq!(groups.last().unwrap().end, OCTAVE_COUNT);
        assert!(groups.windows(2).all(|pair| pair[0].end == pair[1].start));
        assert!(groups.iter().all(|group| !group.is_empty()));
    }
}

#[test]
fn centres_are_the_geometric_mean_of_the_merged_octaves() {
    for (band, &center) in BAND_CENTERS_HZ.iter().enumerate() {
        assert_eq!(TracedBands::OCTAVES.center_hz(band), center);
    }
    for count in 1..=8 {
        let bands = TracedBands::new(count).unwrap();
        for band in 0..bands.count() {
            let octaves = &BAND_CENTERS_HZ[bands.octaves(band)];
            let mean = (octaves.iter().map(|c| f64::from(c.ln())).sum::<f64>()
                / octaves.len() as f64)
                .exp();
            assert!((f64::from(bands.center_hz(band)) / mean - 1.0).abs() < 1.0e-5);
        }
    }
}

#[test]
fn crossovers_lie_on_octave_edges_between_bands() {
    for band in 1..OCTAVE_COUNT {
        let edge = (BAND_CENTERS_HZ[band - 1] * BAND_CENTERS_HZ[band]).sqrt();
        assert!((TracedBands::OCTAVES.crossover_hz(band) / edge - 1.0).abs() < 1.0e-6);
    }
    let three = TracedBands::new(3).unwrap();
    assert!((three.crossover_hz(1) / (125.0 * 250.0_f32).sqrt() - 1.0).abs() < 1.0e-6);
    assert!((three.crossover_hz(2) / (1000.0 * 2000.0_f32).sqrt() - 1.0).abs() < 1.0e-6);
}

#[test]
fn histogram_stride_follows_the_band_count() {
    let two = TracedBands::new(2).unwrap();
    assert_eq!(two.values_per_sample(), 8);
    assert_eq!(two.amplitude_index(0, 0, AMPLITUDE_REAL, 1), 1);
    assert_eq!(two.amplitude_index(0, 0, AMPLITUDE_IMAGINARY, 0), 2);
    assert_eq!(two.amplitude_index(0, 1, AMPLITUDE_REAL, 0), 4);
    assert_eq!(two.amplitude_index(1, 0, AMPLITUDE_REAL, 0), 8);
}
