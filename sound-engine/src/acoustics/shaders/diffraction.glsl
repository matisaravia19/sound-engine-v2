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
// covers (edgeSampleLength). From there it connects to the source, and may
// also continue from the edge point in a new direction, as sound the edge
// source sends on toward a wall or another edge. That sound's directivity
// depends on where it goes, so it is applied at the path's next vertex.

// Denominators of beta below this are clamped. They vanish only at the
// stationary point of an end exactly on a shadow or reflection boundary.
const float EDGE_BETA_EPSILON = 1.0e-6;

// Angle within which a point counts as lying on one of the edge's faces.
const float EDGE_FACE_RADIANS = 1.0e-3;

// Angle of `point` around the edge, from the face at -angle/2 of the exterior
// bisector through the air, with its radial and axial edge coordinates.
// Points within EDGE_FACE_RADIANS of a face are put on it, since rounding
// moves points that lie on a face, like another edge sharing it, to either
// side. False when the point is inside the wedge or on the edge line.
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
    if (theta < -EDGE_FACE_RADIANS || theta > edge.edge_angle_radians + EDGE_FACE_RADIANS) {
        return false;
    }
    theta = clamp(theta, 0.0, edge.edge_angle_radians);
    return true;
}

// True when `point` lies on one of the edge's faces, as another edge sharing
// that face does.
bool onEdgeFace(DiffractionEdge edge, vec3 point) {
    float theta;
    float radius;
    float axial;
    edgeCoordinates(edge, point, theta, radius, axial);
    return radius > RAY_EPSILON
        && (abs(theta) < EDGE_FACE_RADIANS
            || abs(theta - edge.edge_angle_radians) < EDGE_FACE_RADIANS);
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
            beta += sin(phi) / max(cosh_nu_eta - cos(phi), EDGE_BETA_EPSILON);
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
    return -nu / (4.0 * PI) * edgeDirectivity(edge, origin, edge_point, source)
        / (to_origin * to_source);
}

// Edge length one strip crossing stands for. Rays leaving the spreading
// origin cross the strip with area density cos / d^2 per unit solid angle, so
// a crossing covers d^2 / cos of strip area per steradian (the caller applies
// the 4*PI/N measure), and the strip is `diffraction_radius` wide, so that
// area covers d^2 / (cos * radius) meters of edge.
float edgeSampleLength(DiffractionEdge edge, vec3 direction, float spreading_distance) {
    float cos_crossing = abs(dot(direction, edge.positive_plane_normal));
    if (cos_crossing <= DIRECTION_EPSILON || edge.diffraction_radius <= 0.0) {
        return 0.0;
    }
    return spreading_distance * spreading_distance / (cos_crossing * edge.diffraction_radius);
}
