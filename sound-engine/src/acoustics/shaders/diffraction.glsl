// -----------------------------------------------------------------------------
// Uncertainty-Based Diffraction (UBD) at diffraction strips
// -----------------------------------------------------------------------------
//
// Stephenson's UBD model (Pohl & Stephenson, DAGA 2012, eqs. 1-2): a particle
// passing an edge at bypass distance a is deflected by an angle eps with
// density
//     D(eps) = D0 / (1 + 2 u^2),   u = 2 b eps,   b = 6 a cos(eps1),
// where b is the apparent slit width, eps1 the incidence angle on the
// transparent wall over the edge, and distances are in wavelengths. The strip
// is that transparent wall: a is the hit's distance to the edge along it.
// Deflection spans the full circle, eps in [-PI, PI], so particles can bend
// into the shadow and back toward the lit side alike, and D0 normalizes D
// over that range. Energy is redistributed, never created or removed.
//
// In 3D the deflection rotates the direction about the edge, and eps and eps1
// are measured in the plane perpendicular to the edge. The component along the
// edge is kept up to the cone's Fresnel width (below).

// A direction relative to an edge: `along` the edge, and a unit `across`
// direction in the plane perpendicular to it, of length `across_length`.
struct EdgeFrame {
    float along;
    vec3 across;
    float across_length;
    // k = 2 sqrt(2) b per band, so that 1 + 2 u^2 = 1 + (k eps)^2.
    float k[8];
};

// Builds the frame and per-band UBD parameters for a ray crossing a strip at
// `distance_to_edge` meters from the edge. False for rays running along the
// edge, which never cross the strip at an angle.
bool edgeFrame(DiffractionEdge edge, vec3 direction, float distance_to_edge, out EdgeFrame frame) {
    frame.along = dot(direction, edge.edge_dir);
    vec3 across = direction - frame.along * edge.edge_dir;
    frame.across_length = length(across);
    if (frame.across_length <= DIRECTION_EPSILON) {
        return false;
    }
    frame.across = across / frame.across_length;
    float cos_incidence = abs(dot(frame.across, edge.positive_plane_normal));
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        float wavelength = pc.speed_of_sound / BAND_CENTER_HZ[band];
        float slit_width = 6.0 * distance_to_edge * cos_incidence / wavelength;
        frame.k[band] = 2.0 * sqrt(2.0) * slit_width;
    }
    return true;
}

// Density of the deflection eps. Small k (a particle passing through the
// edge) tends to the uniform circle.
float ubdDensity(float k, float eps) {
    if (k < 1.0e-4) {
        return 1.0 / TWO_PI;
    }
    float scaled = k * eps;
    return k / (2.0 * atan(k * PI)) / (1.0 + scaled * scaled);
}

// Probability that the deflection is below eps, for eps in [-PI, PI].
float ubdCumulative(float k, float eps) {
    if (k < 1.0e-4) {
        return 0.5 + eps / TWO_PI;
    }
    return 0.5 + atan(k * eps) / (2.0 * atan(k * PI));
}

// Inverts ubdCumulative for a uniform sample.
float sampleUbdDeflection(float k, float uniform_sample) {
    float centered = 2.0 * uniform_sample - 1.0;
    if (k < 1.0e-4) {
        return centered * PI;
    }
    return tan(centered * atan(k * PI)) / k;
}

// -----------------------------------------------------------------------------
// The diffraction cone
// -----------------------------------------------------------------------------
//
// Keller's law keeps the direction's component along the edge, z = cos(beta),
// so a deflected ray leaves on a cone. That cone is a delta, which a point
// source can never be connected through, and it is exact only for an infinite
// frequency. The diffracted field is formed by the edge points within a
// Fresnel zone of the stationary point along the edge, where the path is
// within half a wavelength of the shortest one. For distances d1, d2 to both
// ends, an offset s along the edge changes z by s sin^2(beta) (1/d1 + 1/d2),
// and the zone's half-wavelength radius is
//     s_F^2 = lambda / (sin^2(beta) (1/d1 + 1/d2)),
// so the cone has width w = sin(beta) sqrt(lambda (1/d1 + 1/d2)) in z. It is
// a normalized Gaussian window, exp(-PI dz^2 / w^2) / w, renormalized to the
// valid range z in [-1, 1]. Directions are measured by dz deps (solid angle in
// these coordinates), so the deflection density is D(eps) times this window.

// Cone width in z for one band, given 1/d1 + 1/d2.
float coneWidth(float across_length, float wavelength, float inverse_distances) {
    return max(across_length * sqrt(wavelength * inverse_distances), 1.0e-5);
}

// Mass of the window centred on `center` inside z in [-1, 1].
float coneMass(float center, float width) {
    float scale = sqrt(PI) / width;
    return 0.5 * (erfApprox((1.0 - center) * scale) - erfApprox((-1.0 - center) * scale));
}

// Window density at z for a cone of `width` around `center`.
float coneDensity(float z, float center, float width) {
    float exponent = PI * ((z - center) / width) * ((z - center) / width);
    // Tails below e^-40 are dropped rather than left to underflow, so a
    // contribution is either negligible-but-exact or zero at every amplitude.
    if (exponent > WINDOW_TAIL_EXPONENT) {
        return 0.0;
    }
    return exp(-exponent) / (width * max(coneMass(center, width), 1.0e-6));
}

// Samples z from the window by rejection, so its density is coneDensity.
// Returns false in the rare case that every attempt falls outside [-1, 1].
bool sampleCone(float center, float width, inout uint random_state, out float z) {
    // The window's standard deviation is width / sqrt(2 PI).
    float sigma = width / sqrt(TWO_PI);
    for (uint attempt = 0u; attempt < 16u; ++attempt) {
        z = center + sigma * normalSample(random_state);
        if (abs(z) < 1.0) {
            return true;
        }
    }
    return false;
}

// The direction leaving the edge with component z along it, rotated by eps
// about the edge from the incoming direction.
vec3 deflectedDirection(DiffractionEdge edge, EdgeFrame frame, float eps, float z) {
    vec3 rotated = cos(eps) * frame.across + sin(eps) * cross(edge.edge_dir, frame.across);
    return normalizeOrZero(z * edge.edge_dir + sqrt(max(1.0 - z * z, 0.0)) * rotated);
}

// -----------------------------------------------------------------------------
// Transmitted and deflected parts
// -----------------------------------------------------------------------------
//
// A deflection smaller than the Fresnel width of a straight path through the
// crossing cannot be told from no deflection. A perpendicular offset delta at
// the crossing lengthens the path by delta^2 (1/d1 + 1/d2) / 2, which reaches
// half a wavelength at delta_F^2 = lambda / (1/d1 + 1/d2), and turns the
// direction in the plane perpendicular to the edge by delta (1/d1 + 1/d2) /
// sin(beta). So
//     eps0 = sqrt(lambda (1/d1 + 1/d2)) / sin(beta).
//
// A path hitting the strip and connecting to the source leaves out
// deflections below eps0 when the straight connection between its previous
// vertex and the source exists: that connection crosses the strip and carries
// them instead, attenuated by T. If a surface blocks the straight connection
// (the shadow side of the edge), the small deflections carry the only energy
// there and are kept. Sampled continuations always use the whole of D: the
// split only decides which connection carries the energy.
//
// T must equal what the left-out deflections would have carried. They come
// from the strip hits around the crossing whose deflection toward the source
// is below eps0, a patch about a Fresnel zone wide, where the bypass distance
// a, and so D, changes. Moving the hit by da along the strip changes the
// needed deflection by da cos(eps1) (1/d1 + 1/d2) / sin(beta), so
//     T = Int_{-eps0}^{eps0} D_{a(eps)}(eps) deps,   a(eps) = a_c + eps / G,
// counting only hits on the strip, 0 <= a <= its radius. For a lone strip
// this reproduces exactly the energy of blocking the connection; overlapping
// strips then attenuate each other's connections instead of cutting them.

// Straight-through width eps0 for one band, given 1/d1 + 1/d2.
float straightWidth(float across_length, float wavelength, float inverse_distances) {
    return min(sqrt(wavelength * inverse_distances) / max(across_length, 1.0e-3), PI);
}

const uint TRANSMISSION_STEPS = 16;

// T for one band of a connection crossing a strip at `distance_to_edge`.
// The integral is taken over the cumulative distribution of D at the
// crossing, which flattens its peak, so a few midpoints suffice.
float transmittedFraction(
    DiffractionEdge edge,
    EdgeFrame frame,
    uint band,
    float distance_to_edge,
    float inverse_distances
) {
    float wavelength = pc.speed_of_sound / BAND_CENTER_HZ[band];
    float straight = straightWidth(frame.across_length, wavelength, inverse_distances);
    float cos_incidence = max(abs(dot(frame.across, edge.positive_plane_normal)), 1.0e-3);
    // Meters of bypass distance per radian of needed deflection.
    float meters_per_radian = frame.across_length / (cos_incidence * inverse_distances);
    // UBD's k per meter of bypass distance (see edgeFrame).
    float k_per_meter = frame.k[band] / max(distance_to_edge, 1.0e-6);
    float center_k = frame.k[band];
    float low = ubdCumulative(center_k, -straight);
    float high = ubdCumulative(center_k, straight);
    float total = 0.0;
    for (uint step = 0u; step < TRANSMISSION_STEPS; ++step) {
        float cumulative = low + (float(step) + 0.5) / float(TRANSMISSION_STEPS) * (high - low);
        float eps = sampleUbdDeflection(center_k, cumulative);
        float bypass = distance_to_edge + eps * meters_per_radian;
        if (bypass < 0.0 || bypass > edge.diffraction_radius) {
            continue;
        }
        total += ubdDensity(k_per_meter * bypass, eps) / ubdDensity(center_k, eps);
    }
    return clamp(total / float(TRANSMISSION_STEPS) * (high - low), 0.0, 1.0);
}

// Samples the continuation of a deflected path.
//
// Each band has its own D and cone, so one ray cannot follow all of them. One
// band is picked uniformly and proposes eps and z; every band is then weighted
// by its own density over the mixture of all eight. This keeps each band's
// expected energy exact while the ray takes a single direction.
//
// The far end of the continuation is unknown, so its cone width assumes it
// lies as far beyond the edge as the spreading origin is before it.
vec3 sampleDeflection(
    DiffractionEdge edge,
    EdgeFrame frame,
    float spreading_distance,
    inout uint random_state,
    inout vec4 energy_low,
    inout vec4 energy_high
) {
    float inverse_distances = 2.0 / max(spreading_distance, RAY_EPSILON);
    float widths[8];
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        widths[band] = coneWidth(
            frame.across_length, pc.speed_of_sound / BAND_CENTER_HZ[band], inverse_distances
        );
    }
    uint proposal = min(uint(randomFloat(random_state) * float(BAND_COUNT)), BAND_COUNT - 1u);
    float eps = sampleUbdDeflection(frame.k[proposal], randomFloat(random_state));
    float z;
    if (!sampleCone(frame.along, widths[proposal], random_state, z)) {
        return vec3(0.0);
    }
    float density[8];
    float mixture = 0.0;
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        density[band] = ubdDensity(frame.k[band], eps)
            * coneDensity(z, frame.along, widths[band]);
        mixture += density[band];
    }
    mixture /= float(BAND_COUNT);
    for (uint band = 0u; band < 4u; ++band) {
        energy_low[band] *= density[band] / mixture;
        energy_high[band] *= density[band + 4u] / mixture;
    }
    return deflectedDirection(edge, frame, eps, z);
}

// Energy per band that the edge sends from the source along the path, as a
// weight on the path's energy: D(eps), zero within eps0 when
// `straight_connected`, times the cone window for the direction toward the
// source, over its squared distance. `spreading_distance` is the
// unfolded distance back to the point the incoming energy spreads from.
//
// `stationary_length` returns the delay every connection in the cone shares:
// the length from that point to the source through the stationary point, on
// the line through `position` parallel to the edge, where the axial components
// of both legs match.
void edgeConnectionWeights(
    EdgeFrame frame,
    DiffractionEdge edge,
    vec3 position,
    float spreading_distance,
    bool straight_connected,
    out vec4 weight_low,
    out vec4 weight_high,
    out float stationary_length
) {
    weight_low = vec4(0.0);
    weight_high = vec4(0.0);
    vec3 to_source = pc.source_position - position;
    float source_distance = length(to_source);
    stationary_length = spreading_distance + source_distance;
    if (source_distance <= RAY_EPSILON || spreading_distance <= RAY_EPSILON) {
        return;
    }
    // Unfolded about the line, the two legs become one straight segment from
    // the spreading origin's radial distance to the source's.
    float source_axial = dot(to_source, edge.edge_dir);
    float source_radial = sqrt(max(source_distance * source_distance - source_axial * source_axial, 0.0));
    float origin_axial = -frame.along * spreading_distance;
    float origin_radial = frame.across_length * spreading_distance;
    float unfolded_radial = origin_radial + source_radial;
    float unfolded_axial = source_axial - origin_axial;
    stationary_length = sqrt(unfolded_radial * unfolded_radial + unfolded_axial * unfolded_axial);
    vec3 source_direction = to_source / source_distance;
    float z = dot(source_direction, edge.edge_dir);
    vec3 radial = source_direction - z * edge.edge_dir;
    if (length(radial) <= DIRECTION_EPSILON) {
        return;
    }
    vec3 toward = normalize(radial);
    float eps = atan(dot(cross(frame.across, toward), edge.edge_dir), dot(frame.across, toward));
    float inverse_distances = 1.0 / spreading_distance + 1.0 / source_distance;
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        float width = coneWidth(
            frame.across_length, pc.speed_of_sound / BAND_CENTER_HZ[band], inverse_distances
        );
        float straight = straightWidth(
            frame.across_length, pc.speed_of_sound / BAND_CENTER_HZ[band], inverse_distances
        );
        float deflection = !straight_connected || abs(eps) >= straight
            ? ubdDensity(frame.k[band], eps)
            : 0.0;
        float weight = deflection * coneDensity(z, frame.along, width)
            / (source_distance * source_distance);
        if (band < 4u) {
            weight_low[band] = weight;
        } else {
            weight_high[band - 4u] = weight;
        }
    }
}

// -----------------------------------------------------------------------------
// Connections through strips
// -----------------------------------------------------------------------------

// Upper bound on strips one connection is traced through; a connection
// crossing more is treated as blocked. Across a grating of overlapping
// strips, such as RS7, a connection crosses more than 16.
const uint MAX_CONNECTION_CROSSINGS = 64;

// Traces the straight segment from `origin` to `target`. Returns false if a
// surface blocks it; otherwise multiplies the band transmittances by T of
// every strip it crosses, each with the Fresnel width of this segment.
// This writes `hit_payload`, so it must not run while a continuation hit is unread.
bool traceTransmittance(vec3 origin, vec3 target, inout vec4 low, inout vec4 high) {
    vec3 offset = target - origin;
    float total = length(offset);
    if (!finiteFloat(total)) {
        return false;
    }
    if (total <= 2.0 * RAY_EPSILON) {
        return true;
    }
    vec3 direction = offset / total;
    vec3 position = origin;
    float traveled = 0.0;
    for (uint crossing = 0u; crossing < MAX_CONNECTION_CROSSINGS; ++crossing) {
        float remaining = total - traveled;
        if (remaining <= 2.0 * RAY_EPSILON) {
            return true;
        }
        // Miss record 0 reports HIT_NONE; surfaces and strips route to their
        // closest-hit records, which report the first interaction.
        hit_payload.hit_type = HIT_NONE;
        traceRayEXT(
            tlas,
            gl_RayFlagsOpaqueEXT,
            CONTINUATION_GEOMETRY_MASK,
            0,
            0,
            0,
            position,
            RAY_EPSILON,
            direction,
            remaining - RAY_EPSILON,
            0
        );
        if (hit_payload.hit_type == HIT_NONE) {
            return true;
        }
        if (hit_payload.hit_type != HIT_DIFFRACTION_EDGE) {
            return false;
        }
        traveled += hit_payload.t;
        position = origin + direction * traveled;
        DiffractionEdge edge = diffraction_edges.edges[hit_payload.data_id];
        EdgeFrame frame;
        if (!edgeFrame(edge, direction, hit_payload.edge_coordinates.x, frame)) {
            continue;
        }
        float inverse_distances = 1.0 / max(traveled, RAY_EPSILON)
            + 1.0 / max(total - traveled, RAY_EPSILON);
        for (uint band = 0u; band < BAND_COUNT; ++band) {
            float transmitted = transmittedFraction(
                edge, frame, band, hit_payload.edge_coordinates.x, inverse_distances
            );
            if (band < 4u) {
                low[band] *= transmitted;
            } else {
                high[band - 4u] *= transmitted;
            }
        }
    }
    return false;
}
