// -----------------------------------------------------------------------------
// Knife-edge diffraction: strip capture, edge loss, and edge continuation
// -----------------------------------------------------------------------------
//
// Rays find edges geometrically through their strips. A strip hit that bends
// is moved onto the physical edge, and the bent path carries the knife-edge
// pressure loss of that edge between its two neighbouring vertices. Only
// bends that the edge actually shadows carry a field: where the straight
// segment between the neighbours is clear, it already carries the attenuated
// total field (see segmentEdgeTransmittance), so a bend would double count.

// True when `direction` leaves the edge into its solid wedge. Paths that start
// inside a solid carry no field, so continuation sampling discards them.
bool insideSolidWedge(DiffractionEdge edge, vec3 direction) {
    vec3 radial = normalizeOrZero(direction - dot(direction, edge.edge_dir) * edge.edge_dir);
    float half_interior = 0.5 * (TWO_PI - edge.edge_angle_radians);
    return dot(radial, -edge.bisector_dir) > cos(half_interior) + DIRECTION_EPSILON;
}

// True when the edge blocks the straight segment between two points.
//
// In the plane perpendicular to the edge, with u along the exterior bisector
// and v along the strip normal, the strip is the half-line v = 0, u > 0 and the
// solid surrounds the half-line u < 0. A blocked segment therefore crosses
// v = 0 at u < 0. This is the sign of the knife-edge parameter nu. It is only
// ambiguous where the segment passes through the edge itself (nu = 0), where
// the lit and shadow factors coincide, so that ambiguity cannot change the field.
bool edgeBlocksSegment(DiffractionEdge edge, vec3 from_point, vec3 to_point) {
    vec3 from_offset = from_point - edge.start;
    vec3 to_offset = to_point - edge.start;
    float from_u = dot(from_offset, edge.bisector_dir);
    float from_v = dot(from_offset, edge.positive_plane_normal);
    float to_u = dot(to_offset, edge.bisector_dir);
    float to_v = dot(to_offset, edge.positive_plane_normal);
    if (from_v * to_v > 0.0 || abs(from_v - to_v) <= DIRECTION_EPSILON) {
        return false;
    }
    float crossing_u = from_u + (to_u - from_u) * from_v / (from_v - to_v);
    return crossing_u < 0.0;
}

// Shadow-side knife-edge pressure factor for a path bent at `edge_position`,
// spread along the edge so the Monte Carlo edge integral recovers it. Zero
// when the edge does not block the path between its neighbours.
//
// The incident leg is unfolded to the virtual receiver
// V = E - incoming_length * incoming_direction, which is the previous edge or
// the listener seen through any mirror reflections. `next_point` is the next
// vertex: the source, a surface hit, or the next edge (Epstein-Peterson).
// The loss is evaluated once at the stationary edge point between V and the
// next vertex, so off-stationary samples do not bias it. A normalized Gaussian
// in edge coordinate distributes that value over about one Fresnel zone,
// sqrt(lambda d1 d2 / (d1 + d2)). Its integral is one, so the edge integral of
// capture * factor equals the stationary value; kernel mass beyond a finite
// edge's ends is lost, as it should be.
const float DIFFRACTION_MIN_KERNEL_WIDTH = 0.01;
const float INV_SQRT_TWO_PI = 0.39894228040143267794;

float diffractionPressureFactor(
    DiffractionEdge edge,
    float edge_coordinate,
    vec3 edge_position,
    vec3 incoming_direction,
    float incoming_length,
    vec3 next_point
) {
    if (incoming_length <= RAY_EPSILON || length(next_point - edge_position) <= RAY_EPSILON) {
        return 0.0;
    }
    vec3 virtual_receiver = edge_position - incoming_length * incoming_direction;
    if (!edgeBlocksSegment(edge, virtual_receiver, next_point)) {
        return 0.0;
    }
    float stationary_t;
    float receiver_distance;
    float next_distance;
    float detour;
    edgeStationaryPath(edge, virtual_receiver, next_point,
                       stationary_t, receiver_distance, next_distance, detour);
    float wavelength = max(pc.diffraction_wavelength, RAY_EPSILON);
    float nu = 2.0 * sqrt(detour / wavelength);
    float fresnel_width = sqrt(wavelength * receiver_distance * next_distance
        / max(receiver_distance + next_distance, RAY_EPSILON));
    float sigma = max(0.5 * fresnel_width, DIFFRACTION_MIN_KERNEL_WIDTH);
    float offset = (edge_coordinate - stationary_t) / sigma;
    float kernel = INV_SQRT_TWO_PI / sigma * exp(-0.5 * offset * offset);
    float factor = sqrt(knifeEdgeEnergyFactor(nu)) * kernel;
    return finiteFloat(factor) ? factor : 0.0;
}

// Converts the solid angle in which a strip hit was sampled into length along
// the edge, so that summing capture * diffractionPressureFactor over sampled
// directions gives the stationary knife-edge factor itself.
//
// A direction sampled at distance a hits strip area a^2 dOmega / cos(i), where
// i is the angle to the strip normal. A normalized triangular kernel K(r) over
// the strip's radial coordinate turns area into edge length. Its support is
// limited to the incident distance so short legs do not project onto far
// strip points. Incident spreading is not part of this measure; the path's
// total 1/length is applied at the source.
float diffractionEdgeCapture(
    DiffractionEdge edge,
    vec3 incoming_direction,
    float distance_to_edge,
    float incoming_distance
) {
    float projected_incidence = abs(dot(incoming_direction, edge.positive_plane_normal));
    float capture_radius = min(edge.diffraction_radius, incoming_distance);
    if (projected_incidence <= DIRECTION_EPSILON || capture_radius <= RAY_EPSILON) {
        return 0.0;
    }
    float radial_kernel = 2.0
        * clamp(1.0 - distance_to_edge / capture_radius, 0.0, 1.0)
        / capture_radius;
    return radial_kernel * incoming_distance * incoming_distance / projected_incidence;
}

// Performs next-event estimation for listener -> ... -> edge -> source.
// Only sources the edge shadows from the previous vertex contribute.
void connectDiffractionToSource(
    DiffractionEdge edge,
    uint edge_id,
    vec3 edge_position,
    float edge_coordinate,
    vec3 incoming_direction,
    float distance_to_edge,
    float edge_path_distance,
    float spreading_origin_distance,
    float path_throughput,
    float monte_carlo_normalization,
    vec3 listener_arrival_direction
) {
    vec3 to_source = pc.source_position - edge_position;
    float source_distance = length(to_source);
    float total_path_length = edge_path_distance + source_distance;
    if (!finiteFloat(source_distance)
        || source_distance <= DIRECTION_EPSILON
        || total_path_length > pc.maximum_path_length) {
        return;
    }

    float incoming_distance = edge_path_distance - spreading_origin_distance;
    float factor = diffractionPressureFactor(
        edge,
        edge_coordinate,
        edge_position,
        incoming_direction,
        incoming_distance,
        pc.source_position
    );
    float capture = diffractionEdgeCapture(
        edge, incoming_direction, distance_to_edge, incoming_distance
    );
    vec3 source_direction = to_source / source_distance;
    // Visibility skips the immediate endpoint along the connection direction;
    // the strip itself is invisible to this surface-only trace.
    if (factor <= 0.0
        || capture <= 0.0
        || !traceVisibility(edge_position, source_direction, source_distance)) {
        return;
    }
    float transmittance = segmentEdgeTransmittance(edge_position, pc.source_position, edge_id);
    float amplitude = pc.source_amplitude
        * path_throughput
        * capture
        * factor
        * transmittance
        / max(total_path_length, RAY_EPSILON)
        * monte_carlo_normalization;
    depositPressure(total_path_length, amplitude, listener_arrival_direction);
}

// Samples the direction leaving an edge bend. The knife-edge loss is applied
// at the next vertex, so this is only a proposal: a power-cosine lobe toward
// the source keeps the common edge-to-source bend cheap, and a uniform sphere
// component keeps every direction reachable, for example toward a second edge.
// The throughput gains this bend's capture measure divided by the mixture PDF.
const float DIFFRACTION_GUIDE_PROBABILITY = 0.8;
const float DIFFRACTION_GUIDE_EXPONENT = 32.0;

bool sampleDiffractionContinuation(
    DiffractionEdge edge,
    vec3 edge_position,
    vec3 incoming_direction,
    float distance_to_edge,
    float incident_distance,
    inout uint random_state,
    inout float path_throughput,
    out vec3 continuation_direction
) {
    vec3 guide_axis = normalizeOrZero(pc.source_position - edge_position);
    float guide_probability = dot(guide_axis, guide_axis) > 0.0
        ? DIFFRACTION_GUIDE_PROBABILITY
        : 0.0;
    if (randomFloat(random_state) < guide_probability) {
        float lobe_pdf;
        if (!samplePowerCosine(guide_axis, DIFFRACTION_GUIDE_EXPONENT, random_state,
                               continuation_direction, lobe_pdf)) {
            return false;
        }
    } else {
        continuation_direction = uniformSphereDirection(random_state);
    }
    if (insideSolidWedge(edge, continuation_direction)) {
        return false;
    }

    float pdf = guide_probability
            * powerCosinePdf(dot(guide_axis, continuation_direction), DIFFRACTION_GUIDE_EXPONENT)
        + (1.0 - guide_probability) / (4.0 * PI);
    float capture = diffractionEdgeCapture(
        edge, incoming_direction, distance_to_edge, incident_distance
    );
    if (!finiteFloat(pdf) || pdf <= 0.0 || capture <= 0.0) {
        return false;
    }
    path_throughput *= capture / pdf;
    return finiteFloat(path_throughput);
}
