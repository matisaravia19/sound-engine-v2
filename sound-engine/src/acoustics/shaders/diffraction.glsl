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
// bend at the edge point into a new direction, as sound the edge source sends
// on toward a wall or another edge. The bend's directivity depends only on
// the directions the sound arrives from and leaves in, and the direction is
// picked in proportion to it (sampleEdgeBend), as a rough wall picks its
// bounce direction in proportion to its own response.

// Denominators of beta below this are clamped. They vanish only at the
// stationary point of an end exactly on a shadow or reflection boundary.
const float EDGE_BETA_EPSILON = 1.0e-6;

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

// Size of one part of beta summed over the axial angle (below) at angle sum
// `a` = nu * phi: |PI - (a mod 2 PI)|, a triangle wave.
float edgePartMass(float a) {
    return abs(PI - mod(a, TWO_PI));
}

// Picks a bend direction at the edge point in proportion to the size of the
// edge's directivity there, with `theta_origin` and `axial_origin` the angle
// around the edge and the axial offset over the radius of where the sound
// arrives from. Returns the direction, nu / (4 PI) * beta over the
// direction's density, which has the sign of beta and is bounded, and that
// density per steradian.
//
// Directions are written as their angle theta around the edge and b, with
// sinh(b) = axial over radial component. Then cosh(eta) = cosh(b + b_o),
// with sinh(b_o) = `axial_origin`, the solid angle is dtheta db / cosh(b)^2,
// and each of beta's four parts is sin(A) / (cosh(S) - cos(A)) with
// A = nu (PI +- theta_o +- theta) and S = nu (b + b_o). Over S a part sums to
// 2 |PI - (A mod 2 PI)| / nu (edgePartMass), a triangle wave in theta, and
// its shape over S has a closed-form inverse. So a part is picked by its
// total, theta from its triangle wave, then S from its shape. The density
// over (theta, b) is the sum of the parts' sizes over their total, so the
// returned value is beta over that sum, times the total and 1 / cosh(b)^2.
bool sampleEdgeBend(
    DiffractionEdge edge,
    float theta_origin,
    float axial_origin,
    inout uint random_state,
    out vec3 direction,
    out float weight,
    out float density
) {
    direction = vec3(0.0);
    weight = 0.0;
    density = 0.0;
    float angle = edge.edge_angle_radians;
    float nu = PI / angle;
    // Each part's angle sum runs linearly over theta through PI, so its
    // triangle wave has at most one corner inside: two linear pieces.
    float part_start[4];
    float part_slope[4];
    float corner[4];
    float mass_before[4];
    float mass[4];
    float total = 0.0;
    for (int part = 0; part < 4; ++part) {
        float sign_origin = (part & 1) == 0 ? -1.0 : 1.0;
        float sign_theta = (part & 2) == 0 ? -1.0 : 1.0;
        float start = nu * (PI + sign_origin * theta_origin);
        float slope = sign_theta * nu;
        float end = start + slope * angle;
        float corner_value = ceil(min(start, end) / PI) * PI;
        float split = corner_value < max(start, end) ? (corner_value - start) / slope : angle;
        float before = 0.5 * (edgePartMass(start) + edgePartMass(start + slope * split)) * split;
        float after = 0.5 * (edgePartMass(start + slope * split) + edgePartMass(end))
            * (angle - split);
        part_start[part] = start;
        part_slope[part] = slope;
        corner[part] = split;
        mass_before[part] = before;
        mass[part] = before + after;
        total += before + after;
    }
    if (!(total > 0.0)) {
        return false;
    }

    // Part, then linear piece, in proportion to their sizes.
    float pick = randomFloat(random_state) * total;
    int chosen = 3;
    for (int part = 0; part < 3; ++part) {
        if (pick < mass[part]) {
            chosen = part;
            break;
        }
        pick -= mass[part];
    }
    float start = part_start[chosen];
    float slope = part_slope[chosen];
    bool first_piece = pick < mass_before[chosen];
    float low = first_piece ? 0.0 : corner[chosen];
    float high = first_piece ? corner[chosen] : angle;
    // Theta from the piece's linear density, by inverting its quadratic CDF.
    float g_low = edgePartMass(start + slope * low);
    float g_high = edgePartMass(start + slope * high);
    float u = randomFloat(random_state);
    float fraction = abs(g_high - g_low) < 1.0e-6
        ? u
        : (sqrt(g_low * g_low + u * (g_high * g_high - g_low * g_low)) - g_low)
            / (g_high - g_low);
    float theta = mix(low, high, fraction);
    // S from 1 / (cosh(S) - cos(A)), whose CDF is atan(q tanh(S / 2)) up to
    // scale, with q = cot(A / 2).
    float a = start + slope * theta;
    float q = 1.0 / tan(0.5 * mod(a, TWO_PI));
    float v = 2.0 * randomFloat(random_state) - 1.0;
    float half_tanh = abs(q) < 1.0e-6 ? v : tan(v * atan(q)) / q;
    float s = 2.0 * atanh(half_tanh);
    float b = s / nu - asinh(axial_origin);

    float beta = 0.0;
    float size = 0.0;
    float cosh_s = cosh(s);
    for (int part = 0; part < 4; ++part) {
        float part_a = part_start[part] + part_slope[part] * theta;
        float denominator = cosh_s - cos(part_a);
        if (!(denominator > 0.0)) {
            return false;
        }
        float value = sin(part_a) / denominator;
        beta += value;
        size += abs(value);
    }
    float cosh_b = cosh(b);
    weight = total * beta / (TWO_PI * size * cosh_b * cosh_b);
    // The same density, from weight = nu / (4 PI) * beta / density.
    density = nu * size * cosh_b * cosh_b / (2.0 * total);
    vec3 side = cross(edge.edge_dir, edge.bisector_dir);
    float around = theta - 0.5 * angle;
    direction = tanh(b) * edge.edge_dir
        + (cos(around) * edge.bisector_dir + sin(around) * side) / cosh_b;
    return finiteFloat(weight) && finiteFloat(density) && density > 0.0
        && finiteVector(direction);
}
