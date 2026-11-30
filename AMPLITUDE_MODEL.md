# Amplitude model

Notes on the tracer's model since it moved from energy to complex amplitude
(branch `amplitude-transport`). Plain language on purpose; the code is the
reference for details.

## The model

- Every ray carries a complex amplitude per octave band, starting at 1.
- Every interaction changes it: its size, its phase, or both.
- When a ray reaches the source (through a connection), its amplitude is
  added into the sample given by the arrival time, adjusted per ear by the
  head model. Nothing else: how it got there does not matter.
- The impulse response is built from those samples: per band, the real part
  as it is and the imaginary part shifted a quarter cycle (Hilbert
  transform), filtered to its band; then the bands are added.

## Mirror echoes (specular reflections)

- A mirror echo is made by a patch of wall around the perfect bounce point
  (the Fresnel zone), bigger for low sounds and smaller for high ones.
- Every ray that hits a wall deposits at the time of the perfect mirror path,
  not at the length of its own route. That length is found by walking back
  from the hit along the ray by the distance travelled since the sound last
  spread out (point P), flipping the source across the hit wall (point Q),
  and measuring P to Q. This is exact for any number of mirror bounces;
  diagrams are in `output/mirror-path-diagrams/`.
- Each ray gets a share of the echo from a bell curve of how close it hit to
  the perfect bounce point. The shares add up to exactly one echo, of
  amplitude 1 / distance.
- A diffuse bounce or continuing from an edge point restarts the walk-back
  point, because the sound really spreads out from there.

Known approximation: when the perfect bounce point is near or past a wall's
edge, the echo fades smoothly as part of the bell falls off the wall. At the
edge it keeps half its energy (reality: half its pressure, so we are about
3 dB too loud there), and past the edge the leftover arrives at the perfect
path's time instead of from the edge. If the edge also has a diffraction
strip, the two may partly count the same sound.

## Transmission

- Transmissive objects are closed meshes whose triangles face outward.
- The transmission is applied once, on entering; leaving is free.
- Continuing rays choose between going through, reflecting or scattering in
  proportion to the energy of each.
- Connections to the source see through transmissive objects (any-hit
  shader) and pick up their pressure factor on the way.
- Materials give the transmitted energy fraction and its phase per band; the
  pressure factor is the square root of the fraction at that phase. For a
  heavy panel (mass law) the phase is close to -90 degrees: it is what makes
  the transmitted sound a causal tail instead of a symmetric smear.

## Diffuse scattering

- A diffuse hit is treated like any other arrival: connect the hit point to
  the source and add the arrival at the real length of that route (listener,
  hit point, source), weighted by the scattering lobe.
- It gets a random up-or-down flip, and a path that scatters diffusely takes
  one too, for the rest of its path. Physically, pieces scattered by a rough
  wall don't line up.
- No extra scaling for now (see the TODO below).

## Reflection phase

- Materials give a reflection phase per band, applied to mirror echoes. Zero
  for rigid walls. A limp panel reflects with a small positive phase.

## Diffraction: edges as rows of tiny sources

The exact edge physics (Biot-Tolstoy-Medwin) treats an edge as a row of tiny
sources:

- Strips only detect edges: a ray crossing a strip picks the edge point beside
  the crossing. Connections are not blocked by strips; the direct sound is
  cut only where real geometry blocks it.
- Each edge point is an arrival: connect it to the source and add it at the
  real length of listener, edge point, source, with the edge formula's
  weight. The weight has its own sign: the edge fills the shadow, slightly
  reduces the direct sound on the lit side, and makes up exactly for the
  direct sound being cut at the shadow boundary. No phase is needed.
- How much edge a crossing stands for comes from how densely rays cross the
  strip. The strip width only changes how many rays sample the edge.
- After the connection, the ray either goes straight on, or (half the time)
  bends at the edge point into a random direction, as the sound that edge
  point sends that way. A bend is an interaction like a wall bounce: it
  counts toward the bounce limit, and its factor depends only on the
  directions the sound arrives from and leaves in. That lets sound bend over
  two edges in a row (over a thick object) or reach a wall after an edge.

Approximation: the second edge's point is the one beside where the ray
crossed its strip, but the bend's factor uses the direction the ray went. With
strips wide compared to the object, this is too loud: over a 1 m thick block,
28% with 4 m strips, 11% with 1 m, within noise at 0.25 m.

Known problem: the edge factor grows very large in a few narrow directions
(straight past the edge, and the mirror directions off its faces). Bending in
a uniformly random direction rarely lands there, but when it does that ray
gets a huge value: loud spikes that jump around as the listener moves.

Checks: traced edge sound matches integrating the edge formula along the
whole edge (within 0.01% for one edge; for two edges over a thick barrier,
see the approximation above); the total sound stays continuous across the shadow boundary; the
analytical diffraction cases match the exact reference within 0.5 dB.

## What phase means in this model

- Rays of one wavefront never interfere with each other: together they make
  one arrival.
- Different arrivals (direct, each echo, the transmitted sound, each edge
  point) add up as pressure in the impulse response, and that is real (comb
  filtering, diffraction).
- An interaction's phase is the other half of its frequency response: any
  response whose size changes with frequency has a matching phase. It is not
  a separate effect to add case by case.

## Results on BRAS (12 seeds, mean band error in dB)

| Scene | Energy model | Amplitude model |
|---|---:|---:|
| RS5, no transmission | 3.71 | 3.69 |
| RS5, mass-law transmission | 3.55 | 3.32 |
| RS6, no transmission | 6.82 | 4.20 |

Behind the RS5 partition the 125 Hz deficit went from about -16 to -18 dB to
about -1 to -4 dB; behind the RS6 block from about -10 dB to between -4 and
+2 dB. Some lit RS5 positions are now about +4 dB too loud at 125 Hz.

## TODO

- Revisit the scaling of diffuse rays. Claude argued that each flipped
  diffuse ray should carry the square root of its share, or the scattered
  sound changes loudness with the number of rays; the user is not convinced,
  and the supporting test assumed random flips for the real wall, so it was
  biased. Settle it with a test that assumes nothing: a simulated bumpy wall
  (real positions and heights, nothing flipped by hand), then compare which
  ray scaling reproduces it at different ray counts.
- The Hilbert step of the impulse response costs a few thousand operations
  per sample with an imaginary part. Only phased arrivals (transmission,
  reflection phase) have one; a long response full of them would be slow.
- Optional: split an arrival between its two neighbouring samples for finer
  timing.
