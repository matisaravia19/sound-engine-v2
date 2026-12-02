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
// one face through the air, and eta from the geometry of the element. The
// weight has its own sign: in the shadow the elements add up to the sound
// bending around the edge; on the lit side they slightly reduce the direct
// sound; at the shadow boundary they make up half of the cut direct sound on
// each side, so the total stays continuous. No phase is needed: the spread of
// delays along the edge forms the diffracted sound.
//
// Paths sample the edge: a path crossing an edge's strip picks the edge point
// beside the crossing, and stands for the edge length its strip crossing
// covers (edgeSampleLength). From there it connects to the source and goes
// straight on: the model is first order, sound that bends at an edge and then
// reflects or bends again is not followed.
//
// Every factor is bounded by the strip's size: distances shorter than the
// strip width are not resolved (edgeSourceWeight), a crossing never covers
// more edge than its footprint (edgeSampleLength), and directions closer to a
// shadow or reflection boundary than the strip's angular size are not
// resolved (edgeDirectivity).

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

// Directivity beta of the edge element at `edge_point` between `origin` and
// `receiver`. Zero when either end is inside the wedge.
float edgeDirectivity(DiffractionEdge edge, vec3 origin, vec3 edge_point, vec3 receiver) {
    float theta_origin;
    float radius_origin;
    float axial_origin;
    float theta_receiver;
    float radius_receiver;
    float axial_receiver;
    if (!edgeCoordinates(edge, origin, theta_origin, radius_origin, axial_origin)
        || !edgeCoordinates(edge, receiver, theta_receiver, radius_receiver, axial_receiver)) {
        return 0.0;
    }
    float axial = dot(edge_point - edge.start, edge.edge_dir);
    float nu = PI / edge.edge_angle_radians;
    // Angular size of the strip seen from the nearer end: closer to a
    // boundary than that, the denominator is not resolved (it vanishes only
    // at the stationary point exactly on a shadow or reflection boundary).
    float strip = max(edge.diffraction_radius, RAY_EPSILON);
    float resolution = strip
        / max(min(length(edge_point - origin), length(edge_point - receiver)), strip);
    float denominator_floor = 0.5 * nu * nu * resolution * resolution;
    // cosh(eta) from the geometry; cosh(nu eta) = (y^nu + y^-nu) / 2 with
    // y = e^eta = x + sqrt(x^2 - 1).
    float x = max(
        (length(edge_point - origin) * length(edge_point - receiver)
            + (axial - axial_origin) * (axial - axial_receiver))
            / (radius_origin * radius_receiver),
        1.0
    );
    float y = x + sqrt(x * x - 1.0);
    float y_nu = pow(y, nu);
    float cosh_nu_eta = 0.5 * (y_nu + 1.0 / y_nu);
    float beta = 0.0;
    for (int a = -1; a <= 1; a += 2) {
        for (int b = -1; b <= 1; b += 2) {
            float phi = nu * (PI + float(a) * theta_origin + float(b) * theta_receiver);
            beta += sin(phi) / max(cosh_nu_eta - cos(phi), denominator_floor);
        }
    }
    return beta;
}

// Pressure that the edge element at `edge_point` sends from `source` to
// `origin` per meter of edge, -nu / (4 PI) beta / (m l), with the two leg
// lengths.
float edgeSourceWeight(
    DiffractionEdge edge,
    vec3 origin,
    vec3 edge_point,
    vec3 source,
    out float to_origin,
    out float to_source
) {
    to_origin = length(edge_point - origin);
    to_source = length(edge_point - source);
    float nu = PI / edge.edge_angle_radians;
    // Distances shorter than the strip are not resolved (they blow up 1 / (m l)
    // where edges meet); the delay still uses the real lengths.
    float strip = max(edge.diffraction_radius, RAY_EPSILON);
    return -nu / (4.0 * PI) * edgeDirectivity(edge, origin, edge_point, source)
        / (max(to_origin, strip) * max(to_source, strip));
}

// Edge length one strip crossing stands for. Rays leaving the spreading
// origin cross the strip with area density cos / d^2 per unit solid angle, so
// a crossing covers d^2 / cos of strip area per steradian (the caller applies
// the 4*PI/N measure), and the strip is `diffraction_radius` wide, so that
// area covers d^2 / (cos * radius) meters of edge.
//
// A crossing never stands for more edge than its own footprint covers: below
// the angle where the ray's footprint (d * sqrt(ray_solid_angle)) already
// spans the strip width, cos is floored, which bounds grazing crossings.
float edgeSampleLength(
    DiffractionEdge edge,
    vec3 direction,
    float spreading_distance,
    float ray_solid_angle
) {
    float cos_crossing = abs(dot(direction, edge.positive_plane_normal));
    if (cos_crossing <= DIRECTION_EPSILON || edge.diffraction_radius <= 0.0) {
        return 0.0;
    }
    float footprint_cos = min(
        1.0, spreading_distance * sqrt(ray_solid_angle) / edge.diffraction_radius
    );
    cos_crossing = max(cos_crossing, footprint_cos);
    return spreading_distance * spreading_distance / (cos_crossing * edge.diffraction_radius);
}
