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
// weight on the path's energy: D(eps) times the cone window for the direction
// toward the source, over its squared distance. `spreading_distance` is the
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
        float weight = ubdDensity(frame.k[band], eps) * coneDensity(z, frame.along, width)
            / (source_distance * source_distance);
        if (band < 4u) {
            weight_low[band] = weight;
        } else {
            weight_high[band - 4u] = weight;
        }
    }
}
