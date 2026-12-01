// One listener-originated path, traced iteratively. Local responses live in
// surface.glsl and diffraction.glsl; deposition in deposit.glsl.

// Chance that a path crossing a strip bends at the edge point rather than
// going straight on.
const float EDGE_SOURCE_PROBABILITY = 0.5;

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
    // Complex pressure per band, starting at one; excludes the 4*PI/N measure.
    BandAmplitude amplitude;
    // Acoustic length from the listener to `vertex`.
    float distance;
    // `distance` at the point the path's sound last spread from: the
    // listener, a diffuse reflection or an edge bend. Mirror reflections and
    // straight strip crossings keep it, so `distance - spreading_start` is the unfolded
    // distance that Fresnel zones and edge sources are computed with.
    float spreading_start;
    // Solid angle this path stands for at the point its sound last spread
    // from: 4*PI/N at the listener, one over the picked direction's density
    // after a diffuse reflection or an edge bend (one path leaves that point).
    // Kept like `spreading_start`; it sizes the path's footprint for the
    // mirror window (specularWeights).
    float ray_solid_angle;
    uint random_state;
    // Interactions so far: surface reflections and strip crossings.
    uint reflections;
};

// Capacity of the list of branches waiting to be traced, set by the host to
// twice the bounce limit: branches run newest first, and each interaction
// sets aside at most two (passing through and diffuse), so the list holds at
// most two per interaction of the chain being traced and never fills up.
layout(constant_id = 0) const uint BRANCH_CAPACITY = 2u;

// Branches this invocation has set aside, newest last. Shader globals are
// private to the invocation.
ListenerPath waiting_branches[BRANCH_CAPACITY];
uint waiting_count = 0u;

// Seeds that give a set-aside branch its own random stream.
const uint THROUGH_STREAM = 0x5bd1e995u;
const uint DIFFUSE_STREAM = 0x27d4eb2du;

// Sets a branch aside to trace after the current one. The capacity always
// suffices (see BRANCH_CAPACITY); the check only keeps the write in bounds.
void setAside(ListenerPath branch) {
    if (waiting_count < BRANCH_CAPACITY) {
        waiting_branches[waiting_count] = branch;
        ++waiting_count;
    }
}

// Takes the newest waiting branch, if any.
bool takeWaiting(out ListenerPath branch) {
    if (waiting_count == 0u) {
        return false;
    }
    --waiting_count;
    branch = waiting_branches[waiting_count];
    return true;
}

bool canTracePath(ListenerPath path) {
    vec4 strongest = max(powerLow(path.amplitude), powerHigh(path.amplitude));
    float strongest_band = max(max(strongest.x, strongest.y), max(strongest.z, strongest.w));
    return finiteFloat(strongest_band)
        && strongest_band >= pc.minimum_throughput
        && finiteVector(path.origin)
        && finiteVector(path.direction)
        && path.distance < pc.maximum_path_length;
}

// Connects to the source from `origin`: if the straight segment is clear,
// deposits `arrival` (the path's amplitude times the vertex's response and
// the last leg's spreading) times the pressure factor of the transmissive
// objects the segment crosses, at the given total path length.
void connectToSource(
    ListenerPath path,
    vec3 origin,
    float arrival_length,
    BandAmplitude arrival
) {
    vec3 offset = pc.source_position - origin;
    float offset_length = length(offset);
    BandAmplitude transmittance;
    if (!finiteFloat(offset_length) || offset_length <= DIRECTION_EPSILON
        || !traceVisibility(origin, offset / offset_length, offset_length, transmittance)) {
        return;
    }
    depositArrival(arrival_length, path.listener_direction, multiplied(arrival, transmittance));
}

// Connects a surface hit to the source through both parts of its response:
// the specular Fresnel window, at the mirror path's length and phase, and the
// Lambert lobe, sqrt(R s cos / PI) / d, at its own route's length with a
// random sign.
void connectSurfaceToSource(
    inout ListenerPath path,
    SceneMaterial material,
    vec3 normal,
    float normalization
) {
    vec3 to_source = pc.source_position - path.vertex;
    float source_distance = length(to_source);
    if (source_distance <= RAY_EPSILON || dot(to_source, normal) <= 0.0) {
        return;
    }
    vec3 origin = path.vertex + normal * RAY_EPSILON;

    vec4 weight_low;
    vec4 weight_high;
    float mirror_length;
    specularWeights(
        path.vertex,
        normal,
        path.direction,
        path.distance - path.spreading_start,
        path.ray_solid_angle,
        weight_low,
        weight_high,
        mirror_length
    );
    if (any(greaterThan(max(weight_low, weight_high), vec4(0.0)))) {
        connectToSource(
            path,
            origin,
            path.spreading_start + mirror_length,
            scaled(
                multiplied(path.amplitude, specularAmplitude(material)),
                weight_low * normalization,
                weight_high * normalization
            )
        );
    }

    vec4 diffuse_low = diffuseAmplitudeLow(material);
    vec4 diffuse_high = diffuseAmplitudeHigh(material);
    if (any(greaterThan(max(diffuse_low, diffuse_high), vec4(0.0)))) {
        float cos_out = dot(to_source, normal) / source_distance;
        float lambert = sqrt(cos_out / PI) / source_distance;
        float weight = randomSign(path.random_state) * lambert * normalization;
        connectToSource(
            path,
            origin,
            path.distance + source_distance,
            scaled(scaled(path.amplitude, diffuse_low, diffuse_high), weight)
        );
    }
}

// Connects the edge point beside a strip crossing to the source as one edge
// source standing for `sample_length` meters of edge (before the 4*PI/N
// measure). The far end of the incoming leg is the spreading origin, found
// like the mirror window's by walking back along the path's unfolded
// distance.
void connectEdgeToSource(
    ListenerPath path,
    DiffractionEdge edge,
    vec3 edge_point,
    vec3 spreading_origin,
    float sample_length,
    float normalization
) {
    float to_origin;
    float to_source;
    float weight = edgeSourceWeight(
        edge, spreading_origin, edge_point, pc.source_position, to_origin, to_source
    );
    if (weight == 0.0) {
        return;
    }
    // The connection leaves from just off the edge into the air, so it does
    // not start on either face.
    connectToSource(
        path,
        edge_point + edge.bisector_dir * RAY_EPSILON,
        path.spreading_start + to_origin + to_source,
        scaled(path.amplitude, weight * sample_length * normalization)
    );
}

// Handles a strip crossing, an interaction like a surface hit: it counts
// toward the bounce limit, and a path past the limit stops there. The edge
// point beside the crossing is connected to the source; then the path either
// goes straight on, or bends at the edge point into a direction picked in
// proportion to the edge's directivity (sampleEdgeBend), as the sound that
// edge source sends that way. Each choice is made with its probability,
// divided out.
bool crossStrip(inout ListenerPath path, HitPayload hit, float normalization) {
    DiffractionEdge edge = diffraction_edges.edges[hit.data_id];
    float spreading_distance = path.distance - path.spreading_start;
    float sample_length = edgeSampleLength(edge, path.direction, spreading_distance);
    if (sample_length <= 0.0) {
        // Parallel to the strip: it covers no edge, so the path passes.
        path.origin = path.vertex + path.direction * RAY_EPSILON;
        return true;
    }
    if (path.reflections >= pc.max_bounces) {
        return false;
    }
    ++path.reflections;
    vec3 spreading_origin = path.vertex - path.direction * spreading_distance;
    vec3 edge_point = edge.start + edge.edge_dir * hit.edge_coordinates.y;
    connectEdgeToSource(path, edge, edge_point, spreading_origin, sample_length, normalization);

    if (randomFloat(path.random_state) < EDGE_SOURCE_PROBABILITY) {
        float to_origin = length(edge_point - spreading_origin);
        float theta_origin;
        float radius_origin;
        float axial_origin;
        vec3 direction;
        float bend_weight;
        float bend_density;
        if (to_origin <= RAY_EPSILON
            || !edgeCoordinates(edge, spreading_origin, theta_origin, radius_origin, axial_origin)
            || !sampleEdgeBend(
                edge,
                theta_origin,
                (axial_origin - dot(edge_point - edge.start, edge.edge_dir)) / radius_origin,
                path.random_state,
                direction,
                bend_weight,
                bend_density
            )) {
            return false;
        }
        // -nu / (4 PI) beta / m of the edge source per meter (beta over the
        // direction's density in bend_weight), times the edge length this
        // crossing stands for, over the chance of bending. The 1 / l of the
        // next leg comes from the spreading of the paths leaving the edge
        // point.
        path.amplitude = scaled(
            path.amplitude,
            -bend_weight * sample_length / (to_origin * EDGE_SOURCE_PROBABILITY)
        );
        path.distance = path.spreading_start + to_origin;
        path.spreading_start = path.distance;
        path.ray_solid_angle = 1.0 / bend_density;
        path.vertex = edge_point;
        path.direction = direction;
        path.origin = edge_point + direction * RAY_EPSILON;
        return true;
    }
    path.amplitude = scaled(path.amplitude, 1.0 / (1.0 - EDGE_SOURCE_PROBABILITY));
    path.origin = path.vertex + path.direction * RAY_EPSILON;
    return true;
}

// Continues a path past a surface it entered, `normal` facing it, by
// splitting it: the part passing through (on a transmissive object) and the
// mirror part always go on, each with exactly its own factor; the diffuse
// part is set aside with a chance equal to its share (diffuseShare), its
// factor over that chance and a random sign. The path itself goes on as the
// mirror part, and stops if the surface has none.
bool continueFromSurface(
    inout ListenerPath path,
    SceneMaterial material,
    vec3 normal,
    vec3 position
) {
    if (isTransmissive(material)) {
        // Straight through: the unfolded path and the point its sound
        // spreads from are unchanged, as after a mirror reflection.
        ListenerPath through = path;
        through.amplitude = multiplied(path.amplitude, transmissionAmplitude(material));
        through.origin = position - normal * RAY_EPSILON;
        through.random_state = hashState(path.random_state ^ THROUGH_STREAM);
        setAside(through);
    }

    float diffuse_share = diffuseShare(material, path.amplitude);
    if (diffuse_share > 0.0 && randomFloat(path.random_state) < diffuse_share) {
        ListenerPath diffuse = path;
        diffuse.random_state = hashState(path.random_state ^ DIFFUSE_STREAM);
        vec3 direction = cosineHemisphereDirection(normal, diffuse.random_state);
        float cos_out = dot(direction, normal);
        if (finiteVector(direction) && cos_out > 0.0) {
            diffuse.amplitude = scaled(
                scaled(path.amplitude, diffuseAmplitudeLow(material), diffuseAmplitudeHigh(material)),
                randomSign(diffuse.random_state) / diffuse_share
            );
            diffuse.direction = direction;
            diffuse.origin = position + normal * RAY_EPSILON;
            // The sound spreads anew from here, and this one branch stands
            // for the directions around its own: one over their density,
            // cos / PI, floored so a grazing direction only widens it.
            diffuse.spreading_start = path.distance;
            diffuse.ray_solid_angle = PI / max(cos_out, DIRECTION_EPSILON);
            setAside(diffuse);
        }
    }

    BandAmplitude mirror = specularAmplitude(material);
    if (!any(greaterThan(max(powerLow(mirror), powerHigh(mirror)), vec4(0.0)))) {
        return false;
    }
    path.amplitude = multiplied(path.amplitude, mirror);
    path.direction = reflect(path.direction, normal);
    path.origin = position + normal * RAY_EPSILON;
    return true;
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

// Traces one segment, connects its end to the source, then continues from
// there. Returns false when the path ends.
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
    path.vertex = position;

    if (hit.hit_type == HIT_DIFFRACTION_EDGE) {
        return crossStrip(path, hit, normalization);
    }

    vec3 normal = normalizeOrZero(hit.world_normal);
    SceneMaterial material = scene_materials.materials[hit.data_id];
    bool entering = dot(normal, path.direction) < 0.0;
    // A path inside a transmissive object was transmitted on entering it;
    // it leaves without another interaction, so the object counts once.
    if (!entering && isTransmissive(material)) {
        path.origin = position + normal * RAY_EPSILON;
        return true;
    }
    if (path.reflections >= pc.max_bounces) {
        return false;
    }
    ++path.reflections;
    // The local response works on the incident side.
    if (!entering) {
        normal = -normal;
    }
    connectSurfaceToSource(path, material, normal, normalization);
    // Past the limit no branch could interact, and so add anything, again.
    if (path.reflections >= pc.max_bounces) {
        return false;
    }
    return continueFromSurface(path, material, normal, position);
}
