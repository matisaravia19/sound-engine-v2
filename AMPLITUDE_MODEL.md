# Amplitude model: what is decided

Working notes for moving the tracer from energy to complex amplitude.
Plain language on purpose; the code is the reference for details.

## The goal

- Every ray carries a complex amplitude per octave band, starting at 1.
- Every interaction changes it: its size, its phase, or both.
- When a ray reaches the source (through a connection), its amplitude is
  added into the sample given by the arrival time, adjusted per ear by the
  head model. Nothing else: how it got there does not matter.
- The impulse response is built from those samples: per band, turn the
  complex values into a signal, filter it to its band, add the bands.

## Already decided and working

### Mirror echoes (specular reflections)

- A mirror echo is made by a patch of wall around the perfect bounce point
  (the Fresnel zone), bigger for low sounds and smaller for high ones.
- Every ray that hits a wall deposits at the time of the perfect mirror path,
  not at the length of its own route. That length is found by walking back
  from the hit along the ray by the distance travelled since the sound last
  spread out (point P), flipping the source across the hit wall (point Q),
  and measuring P to Q. This is exact for any number of mirror bounces;
  diagrams are in `output/mirror-path-diagrams/`.
- Each ray gets a share of the echo from a bell curve of how close it hit to
  the perfect bounce point. The shares add up to exactly one echo. They are
  linear, so they work for amplitude unchanged.
- A diffuse bounce or an edge deflection restarts the walk-back point,
  because the sound really spreads out from there.

Known approximation: when the perfect bounce point is near or past a wall's
edge, the echo fades smoothly as part of the bell falls off the wall. At the
edge it keeps half its energy (reality: half its pressure, so we are about
3 dB too loud there), and past the edge the leftover arrives at the perfect
path's time instead of from the edge. If the edge also has a diffraction
strip, the two may partly count the same sound.

### Transmission

- Transmissive objects are closed meshes whose triangles face outward.
- The transmission is applied once, on entering; leaving is free.
- Continuing rays choose between going through, reflecting or scattering in
  proportion to the energy of each.
- Connections to the source see through transmissive objects (any-hit
  shader) and pick up their transmission on the way.
- Materials give the transmitted fraction and its phase per band. For a
  heavy panel (mass law) the phase is close to -90 degrees: it is what makes
  the transmitted sound a causal tail instead of a symmetric smear.

### Diffuse scattering

- A diffuse hit is treated like any other arrival: connect the hit point to
  the source and add the arrival at the real length of that route (listener,
  hit point, source), weighted by the scattering lobe.
- It gets a random up-or-down flip, which stays with the ray for the rest of
  its path. Physically, pieces scattered by a rough wall don't line up.
- No extra scaling for now (see the TODO below).

### Reflection phase

- Materials give a reflection phase per band, applied to mirror echoes. Zero
  for rigid walls. A limp panel reflects with a small positive phase.

### What phase means in this model

- Rays of one wavefront never interfere with each other: together they make
  one arrival.
- Different arrivals (direct, each echo, the transmitted sound) do add up as
  pressure in the impulse response, and that is real (comb filtering).
- An interaction's phase is the other half of its frequency response: any
  response whose size changes with frequency has a matching phase. It is not
  a separate effect to add case by case.

## Changes needed, no open questions

1. Rays carry one complex amplitude per band instead of energy plus phase.
2. Every factor becomes an amplitude factor: wall reflection, transmission
   (complex), air absorption, and the head model's per-ear gains.
3. Connection weights are split into the echo share (unchanged) and the
   distance falloff, which becomes 1 / distance instead of 1 / distance^2.
4. Random choices (transmit, scatter or mirror) stay; the chosen branch is
   scaled up for the branches not taken, on amplitude.
5. The deposit buffer holds one complex value per sample, ear and band. The
   energy, diffuse and cos/sin slots go away.
6. The impulse response is built straight from those values. The 1/8-period
   merging and the square root go away.
7. Tests check amplitudes, for example 1 / distance for a mirror.

Optional: split an arrival between its two neighbouring samples for finer
timing.

## Decisions for the parts not built yet

### Diffraction (chosen, not built yet)

UBD only describes energy, so it is replaced. An edge is treated as a row of
tiny sources, as the exact edge physics (Biot-Tolstoy-Medwin) describes it:

- Strips only detect edges: a ray crossing a strip picks a point on its edge.
  Connections are no longer blocked by strips; the direct sound is cut only
  where real geometry blocks it.
- Each edge point is an arrival: connect it to the source and add it at the
  real length of listener, edge point, source, with the edge formula's
  weight. The weight has its own sign: the edge fills the shadow, slightly
  reduces the direct sound on the lit side, and makes up exactly for the
  direct sound being cut at the shadow boundary. No phase is needed.
- A ray can continue from the edge point in a new direction carrying the
  edge's weight (edge, then wall, then source).
- Start with one edge per path.

Risks: noise for edges that few rays cross, and the weight grows very large
right at the shadow and reflection boundaries, which needs careful handling.
The rejected alternative was a one-arrival-per-edge formula (UTD): less
noisy, but approximate exactly where RS5 is wrong (low frequencies near the
edge) and needing a phase per band.

## TODO

- Revisit the scaling of diffuse rays. Claude argued that each flipped
  diffuse ray should carry the square root of its share, or the scattered
  sound changes loudness with the number of rays; the user is not convinced,
  and the supporting test assumed random flips for the real wall, so it was
  biased. Settle it with a test that assumes nothing: a simulated bumpy wall
  (real positions and heights, nothing flipped by hand), then compare which
  ray scaling reproduces it at different ray counts.

## Findings to keep in mind

- BRAS RS5 behind the partition is still about 16-18 dB too quiet at 125 Hz
  after adding mass-law transmission. The missing sound is not phase or
  transmission; the diffraction model is the likely place.
- Benchmarks before and after transmission are in `output/bench-20261129/`.
