//! Diffuse reflection and transmission, alone and together, checked by
//! energy.
//!
//! A diffuse (Lambert) reflection has a random phase, so its arrivals add
//! up in energy, not pressure, and the image comparison of
//! [`super::arrivals`] cannot check it. These cases compare instead the
//! traced energy outside every exact arrival's window, band by band, with
//! the energy the scattering surfaces send once from the source to the
//! listener ([`Layout::lambert_energy`]) in the same samples. The exact
//! arrivals (direct sound, transmission, mirror reflections) are still
//! checked as in `arrivals`.
//!
//! Every scene keeps diffuse sound to one reflection: a single scattering
//! plane or box, and objects that only transmit.

use super::arrivals::{banded_mirror, compare, in_arrival_windows};
use crate::case::{Case, CaseScene, Context, Measurement, Trace};
use crate::reference::geometric::{Frame, Layout, Surface, band_center_hz};
use crate::reference::{Complex, SPEED_OF_SOUND};
use glam::DVec3;
use sound_engine::core::error::SoundResult;
use sound_engine::scene::Complex as EngineComplex;

/// Response length in seconds, past every diffuse path of these scenes.
const SECONDS: f64 = 0.2;
/// Largest error of the diffuse energy in a band, in decibels. Diffuse
/// arrivals take random signs, so the energy of one trace is itself random:
/// it spreads by up to about 1.3 dB from seed to seed in these scenes.
const ENERGY_TOLERANCE_DB: f64 = 1.5;
/// Largest relative complex error of an exact arrival.
const ARRIVAL_TOLERANCE: f64 = 0.05;
/// Grid cells along each edge of a scattering quad in the reference sum.
const CELLS: usize = 1000;

pub(super) fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    cases.extend(lambert_plane());
    cases.extend(rough_plane());
    cases.push(transmission_slab());
    cases.push(lambert_behind_slab());
    cases.extend(transmissive_box());
    cases
}

/// One case: a scene, both ends, and which quads scatter.
#[derive(Clone)]
struct DiffuseCase {
    name: String,
    layout: Layout,
    source: DVec3,
    listener: DVec3,
    bounces: u32,
}

impl DiffuseCase {
    fn new(
        name: impl Into<String>,
        layout: &Layout,
        source: DVec3,
        listener: DVec3,
        bounces: u32,
    ) -> Self {
        Self {
            name: name.into(),
            layout: layout.clone(),
            source,
            listener,
            bounces,
        }
    }

    /// The case and its twin with source and listener swapped.
    fn both_ways(self) -> [Case; 2] {
        let swapped = Self {
            name: format!("{}-swapped", self.name),
            source: self.listener,
            listener: self.source,
            ..self.clone()
        };
        [swapped.into_case(), self.into_case()]
    }

    fn into_case(self) -> Case {
        let trace = Trace::new(self.layout.description(), self.bounces, SECONDS);
        Case {
            name: self.name.clone(),
            group: "diffuse",
            seeded: true,
            scene: Some(CaseScene::new(
                &trace,
                vec![(self.source.as_vec3(), self.listener.as_vec3())],
            )),
            run: Box::new(move |context| self.run(context, &trace)),
        }
    }

    fn run(&self, context: &Context, trace: &Trace) -> SoundResult<Vec<Measurement>> {
        let traced = context.trace_bands(trace, self.source.as_vec3(), self.listener.as_vec3())?;
        let (band_count, samples) = (traced.band_count(), traced.sample_count());
        let sample_rate = context.settings.sample_rate;
        let bounces = context.settings.bounces.unwrap_or(self.bounces);
        let images = self.layout.images(
            self.source,
            self.listener,
            bounces,
            SPEED_OF_SOUND * SECONDS,
            band_count,
        );
        let mut measurements = compare(&traced, &images, sample_rate, ARRIVAL_TOLERANCE, None, 0.0);

        let scattering: Vec<usize> = (0..self.layout.quads.len())
            .filter(|&quad| {
                let surface = &self.layout.surfaces[self.layout.quads[quad].surface];
                surface.scattering.iter().any(|&s| s > 0.0)
            })
            .collect();
        let mut expected = vec![vec![0.0; samples]; band_count];
        for &quad in &scattering {
            let energy = self.layout.lambert_energy(
                quad,
                self.source,
                self.listener,
                bounces,
                band_count,
                sample_rate,
                samples,
                CELLS,
            );
            for (sum, own) in expected.iter_mut().zip(energy) {
                for (sum, own) in sum.iter_mut().zip(own) {
                    *sum += own;
                }
            }
        }
        let outside: Vec<usize> = in_arrival_windows(&images, sample_rate, samples)
            .into_iter()
            .enumerate()
            .filter_map(|(sample, inside)| (!inside).then_some(sample))
            .collect();
        for (band, expected) in expected.iter().enumerate() {
            let label = format!("{:.0} Hz", band_center_hz(band, band_count));
            let exact: f64 = outside.iter().map(|&s| expected[s]).sum();
            let energy: f64 = outside
                .iter()
                .map(|&s| {
                    let (re, im) = traced.amplitude(s, 0, band);
                    f64::from(re).powi(2) + f64::from(im).powi(2)
                })
                .sum();
            measurements.push(if exact > 0.0 {
                Measurement::near(
                    format!("diffuse energy {label}"),
                    "dB",
                    10.0 * (energy / exact).max(1.0e-30).log10(),
                    0.0,
                    Some(ENERGY_TOLERANCE_DB),
                )
            } else {
                // Nothing scatters: all energy must sit in the arrivals.
                Measurement::report(format!("stray energy {label}"), "", energy)
            });
        }
        Ok(measurements)
    }
}

/// A hard surface that scatters everything it reflects.
fn lambert() -> Surface {
    Surface {
        scattering: [1.0; 8],
        ..banded_mirror()
    }
}

/// A closed, floating slab that transmits a different share in each band
/// and reflects nothing at normal incidence. It reflects a little at other
/// angles; the reference leaves out sound it reflects specularly into or
/// out of a diffuse reflection, a small error at the angles here.
fn panel(layout: &mut Layout, frame: Frame, min: DVec3, max: DVec3) {
    let transmitted = [0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05, 0.02];
    let phase = [0.0, -0.2, -0.4, -0.6, -0.8, -1.0, -1.2, -1.4];
    let surface = layout.surface(Surface::matched_panel(std::array::from_fn(|band| {
        Complex::from_polar(f64::sqrt(transmitted[band]), phase[band])
    })));
    layout.cuboid(frame, min, max, surface, true);
}

/// Diffuse reflection alone: a tilted plane that scatters everything it
/// reflects, so the only exact arrival is the direct sound.
fn lambert_plane() -> [Case; 2] {
    let frame = Frame::plane(DVec3::ZERO, DVec3::new(0.2, -0.1, 1.0));
    let mut layout = Layout::default();
    let surface = layout.surface(lambert());
    layout.plane(frame, 0.0, 6.0, surface);
    DiffuseCase::new(
        "lambert-plane",
        &layout,
        frame.at(-1.5, 0.3, 1.2),
        frame.at(2.0, -0.5, 0.8),
        1,
    )
    .both_ways()
}

/// Diffuse and mirror reflection together: a plane that scatters a
/// different share in each band.
fn rough_plane() -> [Case; 2] {
    let frame = Frame::plane(DVec3::ZERO, DVec3::new(-0.1, 0.3, 1.0));
    let mut layout = Layout::default();
    let surface = layout.surface(Surface {
        scattering: [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.6, 0.4],
        ..banded_mirror()
    });
    layout.plane(frame, 0.0, 20.0, surface);
    DiffuseCase::new(
        "rough-plane",
        &layout,
        frame.at(-1.0, 0.5, 1.5),
        frame.at(2.5, -0.2, 0.9),
        1,
    )
    .both_ways()
}

/// Transmission alone: a slab between the ends, whose sound comes through
/// once, and nothing else.
fn transmission_slab() -> Case {
    let mut layout = Layout::default();
    panel(
        &mut layout,
        Frame::IDENTITY,
        DVec3::new(-0.1, -3.0, -2.0),
        DVec3::new(0.1, 3.0, 2.0),
    );
    DiffuseCase::new(
        "transmission-slab",
        &layout,
        DVec3::new(-1.5, 0.2, 0.3),
        DVec3::new(1.8, -0.4, -0.2),
        1,
    )
    .into_case()
}

/// Both together: a scattering floor, and a floating slab between the
/// ends that the direct sound and part of the scattered sound cross.
fn lambert_behind_slab() -> Case {
    let mut layout = Layout::default();
    let surface = layout.surface(lambert());
    layout.plane(Frame::IDENTITY, 0.0, 6.0, surface);
    panel(
        &mut layout,
        Frame::IDENTITY,
        DVec3::new(-0.1, -2.5, 0.6),
        DVec3::new(0.1, 2.5, 2.4),
    );
    DiffuseCase::new(
        "lambert-behind-slab",
        &layout,
        DVec3::new(-1.6, 0.4, 1.3),
        DVec3::new(1.9, -0.3, 1.1),
        2,
    )
    .into_case()
}

/// Both in one object: a box whose faces scatter what they reflect and
/// let part of the rest through, heard beside it (diffuse only) and
/// across it (through the box and off its sides).
fn transmissive_box() -> [Case; 2] {
    let mut layout = Layout::default();
    // Absorbing faces on a lossy mass that grows heavier with frequency.
    let odd = [1.5, 1.1, 0.8, 0.6, 0.45, 0.35, 0.25, 0.2];
    let surface = layout.surface(Surface {
        scattering: [1.0; 8],
        ..Surface::panel(
            [EngineComplex::real(0.2); 8],
            odd.map(|mass| EngineComplex::new(0.1, -mass)),
        )
    });
    let frame = Frame::plane(DVec3::new(0.1, -0.2, 0.0), DVec3::new(0.1, 0.2, 1.0));
    layout.cuboid(
        frame,
        DVec3::new(-2.5, -1.8, -0.8),
        DVec3::new(2.5, 1.8, 0.8),
        surface,
        true,
    );
    [
        DiffuseCase::new(
            "transmissive-box-beside",
            &layout,
            frame.at(-3.4, 0.6, 2.1),
            frame.at(3.1, -0.9, 2.6),
            2,
        )
        .into_case(),
        DiffuseCase::new(
            "transmissive-box-across",
            &layout,
            frame.at(-3.3, 0.4, 2.2),
            frame.at(-2.9, -0.3, -2.5),
            2,
        )
        .into_case(),
    ]
}
