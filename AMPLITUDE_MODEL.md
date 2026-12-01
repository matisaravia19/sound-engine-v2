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
- Each ray gets a share of the echo from a bell curve over directions: how
  close the ray's direction (seen from where its sound last spread out) is
  to the direction of the perfect bounce point. Seen from there, the Fresnel
  zone is a cone of directions, the same on any wall, however tilted.
- The bell only counts directions that can reach the wall's plane, so the
  shares add up to exactly one echo, of amplitude 1 / distance, on an
  infinite wall.
- A diffuse bounce or continuing from an edge point restarts the walk-back
  point, because the sound really spreads out from there.

**No spikes.** Every ray also carries how wide it is: the solid angle it
stands for where its sound last spread out (its share of the sphere at the
listener; after a diffuse bounce or an edge bend, one over how likely its
picked direction was, since one ray leaves that point). The bell is never
narrower than that, so no ray can claim more than about two echoes. Rays from
the listener are always far thinner than the Fresnel cone, so this changes
nothing for them. A ray from an edge point or a rough bounce stands for a
wide cone, so it blurs the echo over that cone instead of rarely hitting a
small high-frequency spot with a huge weight. Blur was chosen over spikes on
purpose: it is far less noticeable.

The bell lives in directions, not on the wall. A bell drawn on the wall gave
a ray hitting at a grazing angle far from the bounce point a huge weight (it
stands for a lot of wall), which spiked whenever the point the sound spread
from was close to the wall, like an edge point near the floor.

Known approximations:
- Near or past a wall's edge, the echo fades smoothly as part of the bell
  misses the wall. At the edge it keeps half its energy (reality: half its
  pressure, so we are about 3 dB too loud there), and past the edge the
  leftover arrives at the perfect path's time instead of from the edge. If
  the edge also has a diffraction strip, the two may partly count the same
  sound.
- A bell wider than about a steradian (low frequencies close to a wall)
  reaches farther toward grazing directions than the zone on the wall does,
  so a large finite wall returns slightly less than an infinite one: about 3%
  (0.3 dB) at 62.5 Hz for a 40 m wall a metre away.
- The share of the bell that reaches the plane uses a fitted formula, within
  0.6% of the exact share.

BRAS (65,536 rays, 12 seeds, 3 bounces, 1.25 m strips), before → after:
RS5 3.52 → 2.87 dB, RS5 with transmission 3.89 → 2.79 dB, RS6 6.73 → 6.87 dB.
The seed spread at RS5_LS4_MP2 went from 594-fold to 1.1-fold, and the worst
RS6 spread from 4660-fold to 9-fold.

## Transmission

- Transmissive objects are closed meshes whose triangles face outward.
- The transmission is applied once, on entering; leaving is free.
- Continuing rays split instead of choosing (see "Splitting" below): the part
  going through always continues, next to the mirror part.
- Connections to the source see through transmissive objects (any-hit
  shader) and pick up their pressure factor on the way.
- Materials give the transmitted energy fraction and its phase per band; the
  pressure factor is the square root of the fraction at that phase. For a
  heavy panel (mass law) the phase is close to -90 degrees: it is what makes
  the transmitted sound a causal tail instead of a symmetric smear.

## Splitting

A listener hears one trace, so every trace must be right on its own, not
just on average. When a ray picked at random between mirror, scattered and
through at each wall and was turned up to make up for the rays that went the
other way, each echo depended on how many of the few hundred rays in its
spotlight happened to pick "mirror": up to 13% off at 8 kHz after rough
bounces and up to 28% behind a wall that lets sound through, louder or
quieter by luck.

Now every wall a ray enters is handled by one rule:
- The mirror part always continues, with exactly its share.
- On an object that lets sound through, the part going through always
  continues too, with exactly its share.
- The scattered part is the only random one: with a chance equal to its
  share (weighted by the energy the ray carries per band), an extra ray
  leaves in a random direction, carrying its share over that chance and a
  random sign. Its sound has no fixed phase anyway.

Each ray keeps a short list of the branches it set aside and traces them
newest first. Each interaction sets aside at most two, so the list never
needs more than twice the bounce limit (set when the pipeline is built); no
branch is ever dropped.

Result (exact-solution tests, one trace per seed): worst echo error 13% →
0.5% after rough bounces, 28% → 0.9% through a partly transmissive wall.
Cost in CR4 (3 bounces, 1,401 inferred edges): GPU trace 30.8 → 48.8 ms at
1M rays, 6.8 → 12.5 ms at 262k. Mirror echoes no longer need many rays to
average out luck, so fewer rays may now do.

Edge strips still pick between going straight and bending at random; that is
left for the diffraction redesign.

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
- How much edge a crossing stands for: (4 PI / N) d^2 / (cos W), with d the
  distance from where the ray's sound last spread out, cos how head-on it
  crosses the strip and W the strip width. It undoes the thinning of rays
  with distance and tilt, so every metre of edge counts the same; the edge
  formula then applies the real fading, 1/m and 1/l.
- Crossing a strip is an interaction like a wall bounce: it counts toward
  the bounce limit, and a ray past the limit stops there without connecting.
- After the connection, the ray either goes straight on, or (half the time)
  bends at the edge point, as the sound that edge point sends on. That lets
  sound bend over two edges in a row (over a thick object) or reach a wall
  after an edge. The bend's factor depends only on the directions the sound
  arrives from and leaves in.
- The bend direction is picked in proportion to how loud the edge is in each
  direction, like a rough wall picks its bounce direction. The edge formula
  is four bell-shaped parts, each with a closed-form shape, so a part is
  picked by its size, then a direction from its shape. A bent ray then keeps
  only beta's sign and a factor between -1 and 1 times a fixed amount, so no
  single ray blows up near the shadow and mirror lines.

Approximation: the second edge's point is the one beside where the ray
crossed its strip, but the bend's factor uses the direction the ray went. The
error grows with the strip width compared to the object: over a 1 m thick
block, 17% too quiet with 4 m strips, 8% too loud at 0.25 m, within noise at
0.1 m (how big it gets depends on how bend directions are picked).

Remaining noise: a ray skimming a strip stands for a lot of edge, and two
edges close together (a door frame) give a large 1/m. These were what made
the old spikes worse; on their own they are much milder. In the sandbox room
the peaks went from 3.6 to 0.02-0.11 (old edge model: 0.025).

Checks: traced edge sound matches integrating the edge formula along the
whole edge (within 0.01% for one edge; within 1% for two edges over a thick
barrier with 0.1 m strips, averaged over 8 seeds); the total sound stays
continuous across the shadow boundary; the analytical diffraction cases
match the exact reference within 0.5 dB.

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
