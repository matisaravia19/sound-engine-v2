# Testing and benchmarks

Everything needs a Vulkan SDK with `glslangValidator` on `PATH`. GPU tests
and the bench also need a ray-tracing GPU; device playback needs an audio
output and the `playback` feature.

There are three layers:

1. **Unit tests** check that each piece of code does what it says.
2. **The bench** checks the engine against exact solutions (and, optionally,
   measured rooms) and times its real-time paths.
3. **The bench suite tests** run the same bench cases as ordinary
   `cargo test` tests.

## Unit tests

```text
cargo test --workspace --all-features
```

Unit tests live under each crate's `tests/unit/`, mirroring `src/`, and are
attached to their module with `#[path]`. Tests that need a GPU are ignored by
default. Run them one at a time:

```text
cargo test -p sound-engine --all-features -- --ignored --test-threads=1
```

The native C++ fault-injection tests of the FFT wrapper run only on request:
`cargo test -p vkfft-rs --features native-tests`.

Before committing:

```text
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

## The bench

`bench` is a workspace crate of cases. Each case traces or renders something
whose answer is known and compares the two. Its groups:

| Group | What it checks |
| --- | --- |
| `direct` | Free-field level and delay, occlusion, air absorption |
| `arrivals` | Every image-source arrival, band by band and with its phase: mirrors at any angle, wedges, rooms, transmission, rough surfaces, air |
| `diffuse` | Diffuse (Lambert) reflection and transmission, alone and together: energy outside the exact arrivals against the exact single-scattering energy, plus the exact arrivals |
| `reflection` | Octave levels of planes, parallel planes, transmissive slabs and rooms |
| `diffraction` | Octave levels around rigid wedges against the exact (Biot-Tolstoy-Medwin) field, and continuity across shadow and reflection boundaries |
| `double-diffraction` | Two edges in a row; reported only, no tolerance yet |
| `convolution` | Streaming GPU convolution against exact direct convolution |
| `perf` | Trace, audio-block, convolution, moving-voice and scene-edit times |
| `measured` | BRAS measured rooms (only with `--bras`, see below) |

Run it in release mode:

```text
cargo run --release -p bench                      # every group
cargo run --release -p bench -- --group arrivals  # one group
cargo run --release -p bench -- --list            # list the cases
cargo run --release -p bench -- --help
```

Each run writes `results.csv` (one row per measurement) and `summary.txt`
(passed checks per case) to `output/bench/<time>`, or to `--output DIR`. It
exits with status 1 when a check fails.

### Comparing configurations

Every engine setting option takes a list and sweeps it; the run covers every
combination:

```text
cargo run --release -p bench -- --rays 65536,262144,1048576 --bands 1,4,8
cargo run --release -p bench -- --group diffraction --radius 0.2,0.5,1.25
```

`--rays`, `--bands`, `--rate`, `--radius` (diffraction strip width) and
`--bounces` are the settings; `--seeds N` sets how many ray seeds each case
runs (each seed must pass on its own, since a listener hears one trace).

Tolerances state how close the engine must be at the default settings
(1,048,576 rays, 8 bands, 48 kHz). Cheaper settings are expected to fail some
checks; the sweep shows where. Plot a run with:

```text
uv run --project sound-engine/scripts python sound-engine/scripts/plot_results.py output/bench/<time>
```

which draws how much of its tolerance each case uses, against the swept
setting.

### Adding a case

Cases live in `bench/src/cases/<group>.rs`. Exact solutions live in
`bench/src/reference/` and never call the engine: image sources, a general
image-source search for scenes of rectangles, the energy a Lambert surface
scatters once, the Biot-Tolstoy-Medwin edge integrals and the rigid-wedge
field. A case returns `Measurement`s:
`near(value, expected, tolerance)`, `at_most(value, limit)` or `report(value)`.

### Measured rooms (BRAS)

The BRAS data is not in the repository. Download and prepare it once:

```text
powershell sound-engine/scripts/download_bras_reference.ps1
uv run --project sound-engine/scripts python sound-engine/scripts/prepare_bras_reference.py
uv run --project sound-engine/scripts python sound-engine/scripts/download_bras_extended.py
uv run --project sound-engine/scripts python sound-engine/scripts/prepare_bras_extended.py
```

The RS4 geometry comes from the room's SketchUp files: before preparing,
export each with `export_bras_sketchup.py` (run with Blender's bundled
Python and the SketchUp importer, see its docstring) to
`output/bras-extended-20260909/data/RS4/geometry-<variant>.json`.

Then point the bench at the prepared fixtures:

```text
cargo run --release -p bench -- --bras output/bras-extended-20260909/fixtures --group measured --rays 65536
```

Each setup reports third-octave level errors against the measurements. There
is no exact answer, so these are reported, not checked.

### As tests

`bench/tests/suite.rs` runs the checked groups at the default settings as
ignored tests:

```text
cargo test --release -p bench --test suite -- --ignored
```

## Scripts

`sound-engine/scripts` holds the BRAS download and preparation scripts and
`plot_results.py`. Lint them with
`uv run --project sound-engine/scripts ruff check sound-engine/scripts`.

## Engine examples

```text
cargo run -p sound-engine --example sound_engine_direct_mode
cargo run -p sound-engine --features playback --example sound_engine_runtime_mode
```
