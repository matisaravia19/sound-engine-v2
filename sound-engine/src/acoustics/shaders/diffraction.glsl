// -----------------------------------------------------------------------------
// Edge diffraction: Biot-Tolstoy-Medwin edge sources
// -----------------------------------------------------------------------------
//
// An edge diffracts as a row of secondary sources (Svensson, Fred & Vanderkooy,
// JASA 1999). With the direct sound of a point source being delta(t - r/c)/r,
// an edge element dz at distance m from one end and l from the other adds
//     -nu / (4 PI) * beta / (m l) * dz    at delay (m + l) / c,
// where nu = PI / (open angle of the wedge) and beta sums four terms
//     sin(nu phi) / (cosh(nu eta) - cos(nu phi)),   phi = PI +- theta_a +- theta_b,
// with theta_a, theta_b the angles of both ends around the edge, measured from
// one face through the air (where a face's mirror reflection makes its
// reflection boundary's fade, that term is left out; see edgeSourceWeights),
// and eta from the geometry of the element. The weight has its own sign: in
// the shadow the elements add up to the sound bending around the edge; on the
// lit side they slightly reduce the direct sound; at the shadow boundary they
// make up half of the cut direct sound on each side, so the total stays
// continuous. No phase is needed: the spread of
// delays along the edge forms the diffracted sound.
//
// Paths sample the edge: a path crossing an edge's strip picks the edge point
// beside the crossing, and stands for the edge length its strip crossing
// covers (edgeSampleLength). From there it connects to the source: that is
// the exact first-order edge sound.
//
// Every factor is bounded by the strip's size: distances shorter than the
// strip width are not resolved (edgeSourceWeight) and a crossing never covers
// more edge than its footprint (edgeSampleLength).
//
// Bending (sound that bends at an edge and then reflects or bends again): a
// path is a piece of one wavefront, and the piece that passes an edge at
// distance p turns around it by an angle that depends only on p, like a lens:
//     psi = 1 / (PI k_t p),
// with k_t the wavenumber of the turning frequency (EDGE_BEND_HZ), half the
// pieces toward the edge (into its shadow, positive pressure) and half away from it (negative), on
// Keller's cone. Pieces close to the edge turn far, distant ones barely.
// Summed over all pieces this spreads the sound like Keller's
// edge-diffracted wave near the shadow boundary, |D|^2 = 1 / (2 PI k psi^2):
// rays crossing between p and p + dp fill the angles between psi and
// psi + d psi, and half go each way. One ray carries every band; higher bands
// bend less, so each carries only its share of the piece (edgeBendSettle).
// Nothing is divided by a chance: each bent piece carries at most half its
// own sound, so a chain of bends can never grow louder than the piece it
// started from.

// Angle of `point` around the edge, from the face at -angle/2 of the exterior
// bisector through the air, with its radial and axial edge coordinates.
// False when the point is inside the wedge or on the edge line.
bool edgeCoordinates(
    DiffractionEdge edge,
    vec3 point,
    out float theta,
    out float radius,
    out float axial
) {
    vec3 offset = point - edge.start;
    axial = dot(offset, edge.edge_dir);
    vec3 radial = offset - axial * edge.edge_dir;
    radius = length(radial);
    if (radius <= RAY_EPSILON) {
        return false;
    }
    vec3 side = cross(edge.edge_dir, edge.bisector_dir);
    theta = atan(dot(radial, side), dot(radial, edge.bisector_dir))
        + 0.5 * edge.edge_angle_radians;
    return theta >= 0.0 && theta <= edge.edge_angle_radians;
}

// eta of the edge point `axial` meters along the edge, between an origin and
// a receiver with the given radial and axial edge coordinates, signed by the
// side of the apex (the point of the edge on the shortest path between them)
// the edge point is on. cosh(eta) comes from the geometry.
float edgeEta(
    DiffractionEdge edge,
    vec3 origin,
    vec3 receiver,
    float axial,
    float radius_origin,
    float axial_origin,
    float radius_receiver,
    float axial_receiver
) {
    vec3 point = edge.start + edge.edge_dir * axial;
    float x = max(
        (length(point - origin) * length(point - receiver)
            + (axial - axial_origin) * (axial - axial_receiver))
            / (radius_origin * radius_receiver),
        1.0
    );
    float eta = log(x + sqrt(x * x - 1.0));
    float apex = axial_origin
        + (axial_receiver - axial_origin) * radius_origin / (radius_origin + radius_receiver);
    return axial < apex ? -eta : eta;
}

// Directivity beta of the edge between `origin` and `receiver`, averaged
// over the `window` meters of edge centred on `edge_point` that a strip
// crossing stands for, in three parts: the shadow boundary's two terms (in
// theta_a - theta_b), and the reflection boundary's term of the face at
// theta = 0 (`face_low`, both signs negative) and of the face at the wedge
// angle (`face_high`, both positive). All zero when either end is inside the
// wedge.
//
// Each of beta's four terms, sin(a) / (cosh(nu eta) - cos(a)), peaks sharply
// at the apex when the ends lie near a shadow or reflection boundary (a near
// 0 or 2 PI): one point of the window can then stand for far more than the
// window holds, and a crossing standing for a long piece of edge (a sparse,
// wide tube) would spike. Its average over the window is exact in closed
// form instead: with u = nu eta, the term integrates to
//     (2 / nu) atan(tanh(u / 2) / tan(a / 2)),
// which stays finite across the peak. Along the window eta is taken as
// linear in the edge position (it is, near the apex, where the peak is), so
// the average over the window is the difference of that integral at its two
// ends over their eta difference. A window too short to tell its ends apart
// uses the value at its centre.
void edgeDirectivity(
    DiffractionEdge edge,
    vec3 origin,
    vec3 edge_point,
    vec3 receiver,
    float window,
    out float shadow,
    out float face_low,
    out float face_high
) {
    shadow = 0.0;
    face_low = 0.0;
    face_high = 0.0;
    float theta_origin;
    float radius_origin;
    float axial_origin;
    float theta_receiver;
    float radius_receiver;
    float axial_receiver;
    if (!edgeCoordinates(edge, origin, theta_origin, radius_origin, axial_origin)
        || !edgeCoordinates(edge, receiver, theta_receiver, radius_receiver, axial_receiver)) {
        return;
    }
    float axial = dot(edge_point - edge.start, edge.edge_dir);
    float nu = PI / edge.edge_angle_radians;
    float half_window = 0.5 * max(window, 0.0);
    float eta_low = edgeEta(
        edge, origin, receiver, axial - half_window,
        radius_origin, axial_origin, radius_receiver, axial_receiver
    );
    float eta_high = edgeEta(
        edge, origin, receiver, axial + half_window,
        radius_origin, axial_origin, radius_receiver, axial_receiver
    );
    float eta_span = eta_high - eta_low;
    bool averaged = abs(eta_span) > 1.0e-4;
    float eta_centre = edgeEta(
        edge, origin, receiver, axial,
        radius_origin, axial_origin, radius_receiver, axial_receiver
    );
    // Only for a window too short to average: the denominator vanishes only
    // at the apex exactly on a boundary, and a tiny clamp keeps it finite.
    float denominator_floor = 1.0e-6;
    for (int a = -1; a <= 1; a += 2) {
        for (int b = -1; b <= 1; b += 2) {
            float phi = nu * (PI + float(a) * theta_origin + float(b) * theta_receiver);
            if (abs(sin(phi)) < 1.0e-7) {
                // Exactly on a boundary the term vanishes identically.
                continue;
            }
            float term;
            if (averaged) {
                float tan_half = tan(0.5 * phi);
                float upper = atan(tanh(0.5 * nu * eta_high) / tan_half);
                float lower = atan(tanh(0.5 * nu * eta_low) / tan_half);
                term = 2.0 / nu * (upper - lower) / eta_span;
            } else {
                term = sin(phi) / max(cosh(nu * eta_centre) - cos(phi), denominator_floor);
            }
            if (a != b) {
                shadow += term;
            } else if (a < 0) {
                face_low += term;
            } else {
                face_high += term;
            }
        }
    }
}

// Whether the mirror reflection off the face with air-side `normal`, which
// runs from the edge along `along_face`, already makes the fade at that
// face's reflection boundary, for sound from `source` heard at `origin` at
// `band_hz`. It does on the reflecting side: both ends are in front of the
// face's plane, the mirror point lies on the face, and the edge point lies
// within the Fresnel zone of that reflection, the cone its specular lobe
// spreads over (specularWeights, with the same width and the same floor at
// the path's own solid angle). The face then loses the part of its lobe past
// the edge, which is that side's fade. Past the boundary (mirror point off
// the face) the edge's term stays: the lobe's tail left on the face falls off
// far faster than the true fade, worst at grazing angles, so the mirror does
// not make that side's fade (a 210 degree wedge lost 3 dB at 62.5 Hz without
// the edge's term there).
bool faceMakesFade(
    vec3 normal,
    vec3 along_face,
    vec3 edge_point,
    vec3 origin,
    vec3 source,
    float band_hz,
    float ray_solid_angle
) {
    float origin_height = dot(origin - edge_point, normal);
    float source_height = dot(source - edge_point, normal);
    if (origin_height <= RAY_EPSILON || source_height <= RAY_EPSILON) {
        return false;
    }
    vec3 image = source - 2.0 * source_height * normal;
    vec3 unfolded = image - origin;
    float total = length(unfolded);
    float to_mirror = total * origin_height / (origin_height + source_height);
    float from_mirror = total - to_mirror;
    vec3 mirror_point = origin + unfolded * (to_mirror / total);
    if (dot(mirror_point - edge_point, along_face) <= 0.0) {
        return false;
    }
    float cone = max(pc.speed_of_sound / band_hz * from_mirror / (to_mirror * total), ray_solid_angle);
    float kappa = max(TWO_PI / cone, 1.0e-3);
    // 1 - cos of the angle between the edge point and the mirror point, as
    // seen from the origin.
    vec3 chord = normalize(edge_point - origin) - unfolded / total;
    return kappa * 0.5 * dot(chord, chord) <= FRESNEL_ZONE_EXPONENT;
}

// Pressure per band that the edge sends from `source` to `origin` per meter
// of edge around `edge_point`, -nu / (4 PI) beta / (m l), with beta averaged
// over the `window` meters a crossing stands for, and the two leg lengths.
// A face's reflection term is left out in the bands where its mirror
// reflection makes that fade already (faceMakesFade), or the fade would be
// counted twice; elsewhere (outside the Fresnel zone, past the reflection
// boundary, or where the mirror cannot reach, as behind a screen) it stays.
// The shadow boundary's terms always stay: the direct sound is a sharp
// visibility test. False when the edge sends nothing.
bool edgeSourceWeights(
    DiffractionEdge edge,
    vec3 origin,
    vec3 edge_point,
    vec3 source,
    float window,
    float ray_solid_angle,
    out float weights[BAND_COUNT],
    out float to_origin,
    out float to_source
) {
    to_origin = length(edge_point - origin);
    to_source = length(edge_point - source);
    float shadow;
    float face_low;
    float face_high;
    edgeDirectivity(edge, origin, edge_point, source, window, shadow, face_low, face_high);
    float nu = PI / edge.edge_angle_radians;
    // Distances shorter than the strip are not resolved (they blow up 1 / (m l)
    // where edges meet); the delay still uses the real lengths.
    float strip = max(edge.diffraction_radius, RAY_EPSILON);
    float scale = -nu / (4.0 * PI) / (max(to_origin, strip) * max(to_source, strip));
    // Air-side normals of the face at theta = 0 and of the face at the wedge
    // angle; each face lies half the wedge angle off the bisector.
    vec3 side = cross(edge.edge_dir, edge.bisector_dir);
    float half_angle = 0.5 * edge.edge_angle_radians;
    vec3 normal_low = sin(half_angle) * edge.bisector_dir + cos(half_angle) * side;
    vec3 normal_high = sin(half_angle) * edge.bisector_dir - cos(half_angle) * side;
    // Directions from the edge into each face.
    vec3 along_low = cos(half_angle) * edge.bisector_dir - sin(half_angle) * side;
    vec3 along_high = cos(half_angle) * edge.bisector_dir + sin(half_angle) * side;
    bool any = false;
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        float hz = bandCenterHz(band);
        float beta = shadow;
        if (!faceMakesFade(normal_low, along_low, edge_point, origin, source, hz, ray_solid_angle)) {
            beta += face_low;
        }
        if (!faceMakesFade(normal_high, along_high, edge_point, origin, source, hz, ray_solid_angle)) {
            beta += face_high;
        }
        weights[band] = scale * beta;
        any = any || weights[band] != 0.0;
    }
    return any;
}

// Edge length one strip crossing stands for (per steradian; the caller
// applies the 4*PI/N measure), or zero if the crossing does not stand for an
// edge point.
//
// A ray stands for its own tube only: it is a source for the edge point
// beside it only if its tube reaches that point, and then for the edge length
// its tube covers. Rays leaving the spreading origin cross the strip with
// area density cos / d^2 per unit solid angle, so a crossing covers d^2 / cos
// of strip area per steradian; across the edge its tube reaches
// d * sqrt(ray_solid_angle) / cos. The crossings within that reach of the
// edge (at most the strip width) share the edge between them, each
// d^2 / (cos * reach) meters, which is the tube's own width along the edge.
// Farther crossings would stand for the sound at their own position, not at
// the edge point, which may differ completely (a shadow boundary of the
// incoming sound can cross the strip).
//
// A grazing tube's footprint is long across the edge: cos is floored where
// the footprint already spans the strip width, so a crossing never stands
// for more edge than its own width.
float edgeSampleLength(
    DiffractionEdge edge,
    vec3 direction,
    float spreading_distance,
    float ray_solid_angle,
    float crossing_distance
) {
    float cos_crossing = abs(dot(direction, edge.positive_plane_normal));
    if (cos_crossing <= DIRECTION_EPSILON || edge.diffraction_radius <= 0.0) {
        return 0.0;
    }
    float footprint = spreading_distance * sqrt(ray_solid_angle);
    cos_crossing = max(cos_crossing, min(1.0, footprint / edge.diffraction_radius));
    float reach = min(edge.diffraction_radius, footprint / cos_crossing);
    if (crossing_distance >= reach || reach <= 0.0) {
        return 0.0;
    }
    return spreading_distance * spreading_distance / (cos_crossing * reach);
}

// Frequency whose wavenumber sets the turn of a bent piece. One ray turns
// one way for every band; each band is right when the turn is its own, and
// bands far from the turning frequency come out too quiet (the share rule
// below is exact only next to the shadow boundary). 250 Hz is the measured
// best compromise on the two-screen and screen-on-floor exact tests. It is a
// frequency, not a band, so merging bands does not move the turn.
const float EDGE_BEND_HZ = 250.0;

float wavenumber(float frequency_hz) {
    return 2.0 * PI * frequency_hz / pc.speed_of_sound;
}

// Angle a piece of wavefront passing the edge at distance `passing` turns by:
// 1 / (PI k_t p), with k_t the turning frequency's wavenumber (see edgeBendSettle
// for how every band rides on that one turn).
float edgeBendAngle(float passing) {
    return 1.0 / (PI * wavenumber(EDGE_BEND_HZ) * passing);
}

// Turns `direction` around the edge axis by `angle`, keeping its angle to the
// edge (Keller's cone).
vec3 turnedAroundEdge(vec3 direction, vec3 edge_dir, float angle) {
    vec3 axial = dot(direction, edge_dir) * edge_dir;
    vec3 across = direction - axial;
    return normalize(axial + cos(angle) * across + sin(angle) * cross(edge_dir, across));
}

// A bent direction leaving the edge point that turned past one of the wedge's
// faces is reflected off that face back into the air: the part of the bent
// wave heading into the face comes back from it, so along a face (where sound
// runs from one edge of a block to the next) the bent wave and its
// reflection add up. False if it is still inside the wedge after that (it
// turned past both faces) or runs along the edge.
bool foldedIntoAir(DiffractionEdge edge, inout vec3 direction) {
    vec3 axial = dot(direction, edge.edge_dir) * edge.edge_dir;
    vec3 radial = direction - axial;
    float radial_length = length(radial);
    if (radial_length <= DIRECTION_EPSILON) {
        return false;
    }
    vec3 side = cross(edge.edge_dir, edge.bisector_dir);
    float half_angle = 0.5 * edge.edge_angle_radians;
    // Angle around the edge as in edgeCoordinates: faces at 0 and edge_angle.
    float theta = atan(dot(radial, side), dot(radial, edge.bisector_dir)) + half_angle;
    if (theta < 0.0) {
        theta = -theta;
    } else if (theta > edge.edge_angle_radians) {
        theta = 2.0 * edge.edge_angle_radians - theta;
    }
    if (theta < 0.0 || theta > edge.edge_angle_radians) {
        return false;
    }
    float around = theta - half_angle;
    direction = axial
        + radial_length * (cos(around) * edge.bisector_dir + sin(around) * side);
    return true;
}

// Fixes a bent piece at its first interaction, `beyond` meters (unfolded)
// past the edge point that is `to_edge` meters from its spreading origin. The
// piece passed the edge at distance `passing` and turned with the turning
// frequency's wavenumber k_t.
//
// The piece keeps its own sound, only spread differently. Across the edge it
// spanned dp; turned, it spans l d psi at l = beyond past the edge (along the
// edge it still widens as from the spreading origin). On its side the next
// piece is on average two crossings away (half turn each way), so its slice
// of the bent wave is `widening` = 2 (m l / (m + l)) |d psi / dp| times the
// solid angle it had, with m = to_edge and |d psi / dp| = 1 / (PI k_t p^2)
// (pieces near the edge spread widely, distant ones barely). From here on it
// is an ordinary ray standing for that wider (or narrower) slice: arrivals
// weigh it by its solid angle, so its pressure factor is the slice's pressure
// times the widening.
//
// One ray carries every band along one turn. A band of wavenumber k would
// turn as 1 / (PI k p), k taken at the band's centre; it rides on the
// turning frequency's turn with the share s = min(1, k_t / k) of the piece (less for higher bands, which bend less),
// which makes every band's sum over pieces Keller's edge-diffracted wave next
// to the shadow boundary, |D|^2 = 1 / (2 PI k psi^2). Bands below the
// turning frequency would need more than the whole piece; they carry all of
// it and come out somewhat too quiet.
// The slice's pressure, keeping the sound, is sqrt(s / widening), and the
// factor sqrt(s * widening).
//
// Bound: next to the shadow boundary Keller's wave grows without limit while
// the exact edge field is half the incoming sound, so the slice's pressure is
// capped at one half: the factor is at most widening / 2, and since arrivals
// weigh the ray by a solid angle `widening` times larger, no arrival of a bent
// piece is ever louder than half of what the same arrival of the unbent piece
// would be.
void edgeBendSettle(
    float passing,
    float to_edge,
    float beyond,
    float solid_angle,
    out float factors[BAND_COUNT],
    out float widening
) {
    float m = max(to_edge, RAY_EPSILON);
    float l = max(beyond, RAY_EPSILON);
    float p = max(passing, RAY_EPSILON);
    // Half the pieces turn each way, so on its side a piece's slice reaches
    // halfway to the next piece on the same side: twice what its own dp maps to.
    float turning = wavenumber(EDGE_BEND_HZ);
    widening = 2.0 * m * l / (m + l) / (PI * turning * p * p);
    // A slice never covers more than every direction.
    widening = min(widening, 4.0 * PI / max(solid_angle, RAY_EPSILON));
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        float share = min(1.0, turning / wavenumber(bandCenterHz(band)));
        factors[band] = min(sqrt(share * widening), 0.5 * widening);
    }
}
