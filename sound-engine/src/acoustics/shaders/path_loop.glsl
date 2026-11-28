// One listener-originated path, traced iteratively. Local responses live in
// surface.glsl and diffraction.glsl; detection and deposition in deposit.glsl.

// Upper bound on strip deflections per path. Strips do not consume the
// reflection budget, so this only stops pathological strip-to-strip loops;
// later crossings pass straight through.
const uint MAX_DEFLECTIONS = 8;

struct ListenerPath {
    // Epsilon-offset origin used only for traversal.
    vec3 origin;
    // Last physical vertex (listener, surface hit or strip crossing), used for
    // acoustic distances, excluding numerical offsets.
    vec3 vertex;
    // Backward propagation direction, from the listener toward the next vertex.
    vec3 direction;
    // Launch direction, used for listener-space panning.
    vec3 listener_direction;
    // Band energies 0-3 and 4-7, starting at one; excludes the 4*PI/N measure.
    vec4 energy_low;
    vec4 energy_high;
    // Acoustic length from the listener to `vertex`.
    float distance;
    uint random_state;
    uint reflections;
    uint deflections;
    // False until the first reflection or deflection; until then the path is
    // the direct sound, which evaluateDirectPath handles.
    bool scattered;
    // True after a diffuse reflection: its arrival time is no longer exact.
    bool diffuse;
    // True while the segment leaving a deflection is traced: its source
    // crossings were already counted by connectDeflectionToSource.
    bool connected;
};

bool canTracePath(ListenerPath path) {
    float strongest = max(
        max(max(path.energy_low.x, path.energy_low.y), max(path.energy_low.z, path.energy_low.w)),
        max(max(path.energy_high.x, path.energy_high.y), max(path.energy_high.z, path.energy_high.w))
    );
    return finiteFloat(strongest)
        && strongest >= pc.minimum_throughput
        && finiteVector(path.origin)
        && finiteVector(path.direction)
        && path.distance < pc.maximum_path_length;
}

// Radius of the source sphere seen by a path of the given unfolded length.
//
// The sphere spans a fixed angle from the listener (it grows with path
// length, as receiver spheres do in classic ray tracing), so every path,
// short or long, is caught by about N * angle^2 / 4 of N listener rays. Its
// bias, about angle^2 / 5 of the energy, is negligible for small angles.
float sourceRadius(float path_length) {
    return max(pc.source_angular_radius * path_length, RAY_EPSILON);
}

// Deposits the energy of a segment that crosses the source sphere.
//
// A ray crossing the sphere with chord length l deposits
// (4 PI / N) * l / V, V the sphere volume. Over all launch directions this
// sums to 1 / d^2 for a source at path length d, so the sphere replaces the
// point-source spreading law. The arrival time uses the ray's closest approach
// to the centre: for direct and mirror paths, sqrt(t^2 + miss^2) is the exact
// image distance, so every ray of that path lands on the same sample.
void detectSource(ListenerPath path, float segment_length, float normalization) {
    if (!path.scattered || path.connected) {
        return;
    }
    vec3 to_center = pc.source_position - path.origin;
    float t_center = dot(to_center, path.direction);
    float miss_squared = max(dot(to_center, to_center) - t_center * t_center, 0.0);
    float along = path.distance + t_center;
    float radius = sourceRadius(along);
    float radius_squared = radius * radius;
    if (miss_squared >= radius_squared) {
        return;
    }
    float half_chord = sqrt(radius_squared - miss_squared);
    float chord = min(t_center + half_chord, segment_length) - max(t_center - half_chord, 0.0);
    if (chord <= 0.0) {
        return;
    }
    float arrival_length = sqrt(along * along + miss_squared);
    float sphere_volume = 4.0 / 3.0 * PI * radius_squared * radius;
    float weight = normalization * chord / sphere_volume
        * pc.source_amplitude * pc.source_amplitude;
    depositEnergy(
        arrival_length,
        path.listener_direction,
        path.diffuse ? ENERGY_DIFFUSE : ENERGY_COHERENT,
        path.energy_low * weight,
        path.energy_high * weight
    );
}

// Next-event estimation at a deflection: the energy that UBD sends from the
// strip point straight into the source sphere, added without waiting for a
// sampled ray to hit it.
//
// Deflection keeps the component along the edge, so the possible rays form a
// cone about the edge. The ray of that cone aimed at the source passes it at
// distance `miss`; the sphere's slice through the cone is a disk of radius
// rho = sqrt(r^2 - miss^2), spanning +-rho / h in eps, h being the source's
// distance from the edge line through the strip point. The sampled estimator
// would add D(eps) * chord / V over that span; here D is integrated exactly
// and the chord replaced by its mean over the disk, PI rho / 2. Averaged over
// listener rays, which hit the disk uniformly, the mean chord is exact.
// Connections blocked by a surface or crossing another strip are left to the
// sampled rays, which deflect there too; this one only covers straight paths.
void connectDeflectionToSource(
    ListenerPath path,
    DiffractionEdge edge,
    EdgeFrame frame,
    float normalization
) {
    vec3 to_source = pc.source_position - path.vertex;
    float axial = dot(to_source, edge.edge_dir);
    vec3 radial = to_source - axial * edge.edge_dir;
    float h = length(radial);
    if (h <= RAY_EPSILON) {
        return;
    }
    vec3 toward = radial / h;
    vec3 aimed = frame.along * edge.edge_dir + frame.across_length * toward;
    float forward = dot(to_source, aimed);
    float miss_squared = max(dot(to_source, to_source) - forward * forward, 0.0);
    float along = path.distance + forward;
    float radius = sourceRadius(along);
    float radius_squared = radius * radius;
    if (forward <= 0.0 || miss_squared >= radius_squared) {
        return;
    }
    float source_distance = length(to_source);
    vec3 source_direction = to_source / source_distance;
    if (!traceVisibility(path.vertex, source_direction, source_distance)
        || segmentCrossesStrip(path.vertex, pc.source_position)) {
        return;
    }

    float rho = sqrt(radius_squared - miss_squared);
    float span = min(rho / h, PI);
    float eps = atan(dot(cross(frame.across, toward), edge.edge_dir), dot(frame.across, toward));
    float low_eps = max(eps - span, -PI);
    float high_eps = min(eps + span, PI);
    vec4 mass_low;
    vec4 mass_high;
    for (uint band = 0u; band < 4u; ++band) {
        mass_low[band] = ubdCumulative(frame.k[band], high_eps)
            - ubdCumulative(frame.k[band], low_eps);
        mass_high[band] = ubdCumulative(frame.k[band + 4u], high_eps)
            - ubdCumulative(frame.k[band + 4u], low_eps);
    }

    float sphere_volume = 4.0 / 3.0 * PI * radius_squared * radius;
    float weight = normalization * (0.5 * PI * rho) / sphere_volume
        * pc.source_amplitude * pc.source_amplitude;
    depositEnergy(
        sqrt(along * along + miss_squared),
        path.listener_direction,
        path.diffuse ? ENERGY_DIFFUSE : ENERGY_COHERENT,
        path.energy_low * mass_low * weight,
        path.energy_high * mass_high * weight
    );
}

// Finds the next surface or strip. Visibility rays have their own payload.
bool traceNextInteraction(ListenerPath path, float max_length, out HitPayload hit) {
    hit_payload.hit_type = HIT_NONE;
    hit_payload.t = 0.0;
    // Instance SBT offsets route surfaces and strips to their hit records.
    traceRayEXT(
        tlas,
        gl_RayFlagsOpaqueEXT,
        CONTINUATION_GEOMETRY_MASK,
        0,
        0,
        0,
        path.origin,
        RAY_EPSILON,
        path.direction,
        max_length,
        0
    );
    hit = hit_payload;
    return hit.hit_type != HIT_NONE && finiteFloat(hit.t) && hit.t >= 0.0;
}

// Traces one segment: detects the source along it, then reflects or deflects
// at its end. Returns false when the path ends.
bool tracePathStep(inout ListenerPath path, float normalization) {
    if (!canTracePath(path)) {
        return false;
    }
    float max_length = max(pc.maximum_path_length - path.distance, RAY_EPSILON);
    HitPayload hit;
    bool found = traceNextInteraction(path, max_length, hit);
    detectSource(path, found ? hit.t : max_length, normalization);
    path.connected = false;
    if (!found) {
        return false;
    }

    vec3 position = path.origin + path.direction * hit.t;
    path.distance += length(position - path.vertex);
    path.vertex = position;

    if (hit.hit_type == HIT_SURFACE) {
        if (path.reflections >= pc.max_bounces) {
            return false;
        }
        ++path.reflections;
        vec3 normal = normalizeOrZero(hit.world_normal);
        vec3 outgoing;
        bool diffuse;
        if (!reflectAtSurface(
            scene_materials.materials[hit.data_id],
            path.direction,
            normal,
            path.random_state,
            path.energy_low,
            path.energy_high,
            outgoing,
            diffuse
        )) {
            return false;
        }
        path.diffuse = path.diffuse || diffuse;
        path.direction = outgoing;
        path.origin = position + normal * RAY_EPSILON;
        path.scattered = true;
        return true;
    }

    DiffractionEdge edge = diffraction_edges.edges[hit.data_id];
    EdgeFrame frame;
    if (hit.hit_type == HIT_DIFFRACTION_EDGE
        && path.deflections < MAX_DEFLECTIONS
        && edgeFrame(edge, path.direction, hit.edge_coordinates.x, frame)) {
        ++path.deflections;
        path.scattered = true;
        connectDeflectionToSource(path, edge, frame, normalization);
        path.direction = sampleDeflection(
            edge,
            frame,
            path.random_state,
            path.energy_low,
            path.energy_high
        );
        path.connected = true;
    }
    path.origin = position + path.direction * RAY_EPSILON;
    return finiteVector(path.direction) && dot(path.direction, path.direction) > 0.0;
}
