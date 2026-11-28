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
// In 3D the deflection rotates the direction about the edge, so the component
// along the edge is kept (Keller's cone), and eps and eps1 are measured in the
// plane perpendicular to the edge.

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

// The direction leaving the edge frame after a deflection by eps about the edge.
vec3 deflectedDirection(DiffractionEdge edge, EdgeFrame frame, float eps) {
    vec3 rotated = cos(eps) * frame.across + sin(eps) * cross(edge.edge_dir, frame.across);
    return normalizeOrZero(frame.along * edge.edge_dir + frame.across_length * rotated);
}

// Samples the continuation of a deflected path.
//
// Each band has its own D, so one ray cannot follow all of them. One band is
// picked uniformly and its D proposes eps; every band is then weighted by its
// own density over the mixture of all eight. This keeps each band's expected
// energy exact while the ray takes a single direction.
vec3 sampleDeflection(
    DiffractionEdge edge,
    EdgeFrame frame,
    inout uint random_state,
    inout vec4 energy_low,
    inout vec4 energy_high
) {
    uint proposal = min(uint(randomFloat(random_state) * float(BAND_COUNT)), BAND_COUNT - 1u);
    float eps = sampleUbdDeflection(frame.k[proposal], randomFloat(random_state));
    float density[8];
    float mixture = 0.0;
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        density[band] = ubdDensity(frame.k[band], eps);
        mixture += density[band];
    }
    mixture /= float(BAND_COUNT);
    for (uint band = 0u; band < 4u; ++band) {
        energy_low[band] *= density[band] / mixture;
        energy_high[band] *= density[band + 4u] / mixture;
    }
    return deflectedDirection(edge, frame, eps);
}
