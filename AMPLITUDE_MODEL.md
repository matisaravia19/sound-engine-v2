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

## Diffraction: edges as rows of tiny sources (first order)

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
- How much edge a crossing stands for: a ray stands only for its own tube.
  It is a source for the edge point beside it only if its tube reaches that
  point (it crosses the strip within its own footprint of the edge), and then
  for the edge length its tube covers: (4 PI / N) d^2 / (cos w), with d the
  distance from where the ray's sound last spread out, cos how head-on it
  crosses the strip and w its footprint's reach across the edge (at most the
  strip width W). A ray crossing farther out would stand for the sound at its
  own position, not at the edge point, and the two can differ completely when
  a shadow boundary of the incoming sound crosses the strip.
- No visibility test is needed between the incoming sound and the edge
  point: the ray's own tube reaches it. (Sound passing over one screen does
  not feed the edge of a second screen hidden behind it, because the rays
  that pass over the first screen cross the second's strip far from its edge,
  outside their own footprint.)
- After the connection the ray goes straight on, unchanged, and going
  straight is free: it does not count toward the bounce limit.

A grazing crossing never stands for more edge than its own footprint width
(cos is floored where the footprint spans the strip), and distances from an
edge point shorter than the strip width are taken as the strip width (the
1 / (m l) of the edge formula).

A crossing stands for a piece of edge, so it uses the edge formula's
directivity averaged over that piece, not its value at one point. Next to a
shadow or reflection boundary the directivity peaks sharply at the apex; a
single point there can be far larger than the piece's average, and a wide
tube (a bent piece, or any sparse ray) standing for a long piece of edge
then spiked to many times the direct sound. Each directivity term has an
exact closed-form integral, (2 / nu) atan(tanh(nu eta / 2) / tan(a / 2)),
finite across the peak, so the average over the piece costs no more than the
point value.

## Diffraction: bending (sound that bends and then reflects or bends again)

A ray is a piece of one wavefront and stands only for itself: nothing it
carries is divided by the chance of what it did. At an edge, the piece of
wavefront bends like a wave bends around an edge:

- How far a piece turns depends only on how close it passed the edge, p (the
  distance between the ray's line and the edge line): psi = 1 / (PI k p),
  with k the wavenumber of 250 Hz (see below).
  Pieces close to the edge turn far, distant pieces barely. The turn keeps the
  angle to the edge (Keller's cone), and the bent piece leaves from the edge
  point.
- With even chance a piece turns toward the edge, into its shadow, and adds
  sound, or away from it, into the lit side, and takes sound away (the edge
  field is +1/2 and -1/2 of the incoming sound on each side of the shadow
  boundary). No reweighting.
- Why this angle: the pieces crossing between p and p + dp fill the angles
  between psi and psi + d psi, half on each side. With psi = 1 / (PI k p),
  their sum spreads the sound like the exact edge-diffracted wave next to the
  shadow boundary, |D|^2 = 1 / (2 PI k psi^2). The constant is derived, not
  fitted.
- One bent ray carries every band, but low bands bend wider than high ones.
  The ray turns as 250 Hz would, and a band of wavenumber k carries a share
  min(1, k_250 / k) of the piece: higher bands bend less, so they carry
  less. Near the shadow boundary this makes every band's sum right; farther
  from it, bands far from 250 Hz come out a few dB too quiet. Bands below
  250 Hz would need more than the whole piece; they carry all of it. 250 Hz
  is the measured best compromise (the turning band was compared on the
  exact two-screen and screen-on-floor tests; tying it to 62.5 Hz or 1 kHz
  loses 5-10 dB at the other end of the spectrum).
- Size and loudness: the bent piece keeps its own sound, only spread
  differently. At its next interaction, l past the edge, its slice of the bent
  wave is wider than its old tube by
  widening = 2 (m l / (m + l)) / (PI k_250 p^2)
  (m from the spreading origin to the edge point; the 2 because on its side
  the next piece is, on average, two crossings away). From there it is an
  ordinary ray with that wider solid angle. Keeping its sound, the slice's
  pressure is sqrt(share / widening) of the unbent sound: Keller's
  edge-diffracted wave. Arrivals weigh a ray by its solid angle, so its
  factor is sqrt(share * widening).
- Bound: next to the shadow boundary Keller's wave grows without limit while
  the exact edge field there is half the incoming sound, so the slice's
  pressure is capped at one half. No arrival of a bent piece is ever louder
  than half of the same arrival of the unbent piece, so a chain of bends can
  never grow louder than the ray it came from, and nothing can blow up at
  corners or grazing crossings. A slice never covers more than every
  direction.
- A piece that just bent stands for the bent wave on its own side of the
  edge's shadow boundary. At the next strip it is a source only for an edge
  point on that same side.
- A bend counts as an interaction toward the bounce limit; going straight
  does not.

Approximations: the bent sound has no extra phase (Keller's -45 degrees far
from the boundary); diffraction near a face's reflection boundary is left to
the mirror's window; after its first interaction a bent piece spreads as if
from its spreading origin. Strips cut off pieces that pass farther than the
strip width, so turns smaller than 1 / (PI k_250 W) are missing: below
about 3 degrees with W = 1.25 m and 20 degrees with W = 0.2 m. On a single wedge the bent pieces never reach the source
again (they leave the edge into open air), so the single-wedge result is the
first-order edge sound.

Consequence: the strip width is part of the model. It must be wide enough
for small turns (about a meter); wide strips cost nothing in
accuracy for the first-order edge sound, since only crossings within their
own footprint of the edge count.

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
