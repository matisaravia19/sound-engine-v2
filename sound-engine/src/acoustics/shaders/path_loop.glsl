// One listener-originated path, traced iteratively. Local responses live in
// surface.glsl and diffraction.glsl; deposition in deposit.glsl.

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
    // The vertex before `vertex`; at a strip, the point whose own connection
    // to the source carries the straight-through energy.
    vec3 previous_vertex;
    // Backward propagation direction, from the listener toward the next vertex.
    vec3 direction;
    // Launch direction, used for listener-space panning.
    vec3 listener_direction;
    // Band energies 0-3 and 4-7, starting at one; excludes the 4*PI/N measure.
    vec4 energy_low;
    vec4 energy_high;
    // Acoustic length from the listener to `vertex`.
    float distance;
    // `distance` at the point the path's energy last spread from: the
    // listener, a diffuse reflection or a deflection. Mirror reflections keep
    // it, so `distance - spreading_start` is the unfolded distance that
    // Fresnel zones are computed with.
    float spreading_start;
    uint random_state;
    uint reflections;
    uint deflections;
    // True after a diffuse reflection: its arrival time is no longer exact.
    bool diffuse;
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

// Connects the path's vertex to the source: unless a surface blocks the
// straight segment from `origin`, deposits the path's energy times the
// per-band weights, which hold the vertex response and the spreading of the
// last leg, and times the transmittance of the strips crossed, at the given
// total path length.
void connectToSource(
    ListenerPath path,
    vec3 origin,
    float normalization,
    float arrival_length,
    uint kind,
    vec4 weight_low,
    vec4 weight_high
) {
    if (all(equal(weight_low, vec4(0.0))) && all(equal(weight_high, vec4(0.0)))) {
        return;
    }
    if (!traceTransmittance(origin, pc.source_position, weight_low, weight_high)) {
        return;
    }
    float scale = normalization * pc.source_amplitude * pc.source_amplitude;
    depositEnergy(
        arrival_length,
        path.listener_direction,
        kind,
        path.energy_low * weight_low * scale,
        path.energy_high * weight_high * scale
    );
}

// Connects a surface hit to the source through both parts of its response:
// the specular Fresnel window and the Lambert lobe, R s cos / PI / d^2.
void connectSurfaceToSource(
    ListenerPath path,
    SceneMaterial material,
    vec3 normal,
    float normalization
) {
    float reflection = clamp(material.reflection, 0.0, 1.0);
    float scattering = clamp(material.scattering, 0.0, 1.0);
    vec3 to_source = pc.source_position - path.vertex;
    float source_distance = length(to_source);
    if (reflection <= 0.0 || source_distance <= RAY_EPSILON
        || dot(to_source, normal) <= 0.0) {
        return;
    }
    vec3 origin = path.vertex + normal * RAY_EPSILON;

    if (scattering < 1.0) {
        vec4 weight_low;
        vec4 weight_high;
        float mirror_length;
        specularWeights(
            path.vertex,
            normal,
            path.direction,
            path.distance - path.spreading_start,
            weight_low,
            weight_high,
            mirror_length
        );
        float specular = reflection * (1.0 - scattering);
        connectToSource(
            path,
            origin,
            normalization,
            path.spreading_start + mirror_length,
            path.diffuse ? ENERGY_DIFFUSE : ENERGY_COHERENT,
            weight_low * specular,
            weight_high * specular
        );
    }
    if (scattering > 0.0) {
        float cos_out = dot(to_source, normal) / source_distance;
        float lambert = reflection * scattering * cos_out / PI
            / (source_distance * source_distance);
        connectToSource(
            path,
            origin,
            normalization,
            path.distance + source_distance,
            ENERGY_DIFFUSE,
            vec4(lambert),
            vec4(lambert)
        );
    }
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

// Traces one segment, connects its end to the source, then reflects or
// deflects there. Returns false when the path ends.
bool tracePathStep(inout ListenerPath path, float normalization) {
    if (!canTracePath(path)) {
        return false;
    }
    float max_length = max(pc.maximum_path_length - path.distance, RAY_EPSILON);
    HitPayload hit;
    if (!traceNextInteraction(path, max_length, hit)) {
        return false;
    }

    vec3 position = path.origin + path.direction * hit.t;
    path.distance += length(position - path.vertex);
    path.previous_vertex = path.vertex;
    path.vertex = position;

    if (hit.hit_type == HIT_SURFACE) {
        if (path.reflections >= pc.max_bounces) {
            return false;
        }
        ++path.reflections;
        vec3 normal = normalizeOrZero(hit.world_normal);
        SceneMaterial material = scene_materials.materials[hit.data_id];
        connectSurfaceToSource(path, material, normal, normalization);
        vec3 outgoing;
        bool diffuse;
        if (!reflectAtSurface(
            material,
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
        if (diffuse) {
            path.diffuse = true;
            path.spreading_start = path.distance;
        }
        path.direction = outgoing;
        path.origin = position + normal * RAY_EPSILON;
        return true;
    }

    DiffractionEdge edge = diffraction_edges.edges[hit.data_id];
    EdgeFrame frame;
    if (hit.hit_type == HIT_DIFFRACTION_EDGE
        && path.deflections < MAX_DEFLECTIONS
        && edgeFrame(edge, path.direction, hit.edge_coordinates.x, frame)) {
        float spreading_distance = path.distance - path.spreading_start;
        vec4 weight_low;
        vec4 weight_high;
        float stationary_length;
        edgeConnectionWeights(
            frame,
            edge,
            position,
            spreading_distance,
            surfacesClear(path.previous_vertex, pc.source_position),
            weight_low,
            weight_high,
            stationary_length
        );
        // The connection leaves from the strip point itself; tmin keeps it
        // off the strip plane it starts on.
        connectToSource(
            path,
            position,
            normalization,
            path.spreading_start + stationary_length,
            path.diffuse ? ENERGY_DIFFUSE : ENERGY_COHERENT,
            weight_low,
            weight_high
        );
        ++path.deflections;
        path.direction = sampleDeflection(
            edge,
            frame,
            spreading_distance,
            path.random_state,
            path.energy_low,
            path.energy_high
        );
        path.spreading_start = path.distance;
    }
    path.origin = position + path.direction * RAY_EPSILON;
    return finiteVector(path.direction) && dot(path.direction, path.direction) > 0.0;
}

// Evaluates the direct path listener -> source exactly, with energy 1/d^2 in
// every band, attenuated by any strip it crosses; the rest of the energy
// arrives deflected, through listener paths hitting that strip.
void evaluateDirectPath() {
    float distance_to_source = length(pc.source_position - pc.listener_position);
    if (!finiteFloat(distance_to_source) || distance_to_source <= DIRECTION_EPSILON) {
        return;
    }
    vec4 low = vec4(1.0);
    vec4 high = vec4(1.0);
    if (!traceTransmittance(pc.listener_position, pc.source_position, low, high)) {
        return;
    }
    // Invocation zero evaluates this once; it is not a listener-sphere Monte
    // Carlo sample, so it does not receive the 4*PI/N term.
    float energy = pc.source_amplitude * pc.source_amplitude
        / (distance_to_source * distance_to_source);
    depositEnergy(
        distance_to_source,
        (pc.source_position - pc.listener_position) / distance_to_source,
        ENERGY_COHERENT,
        low * energy,
        high * energy
    );
}
