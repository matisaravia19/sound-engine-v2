// One listener-originated path, traced iteratively. Local responses live in
// surface.glsl and diffraction.glsl; deposition in deposit.glsl.

// Upper bound on edge sources a path continues from, so sound can bend over
// two edges in a row (over a thick object) without paths looping on edges.
const uint MAX_EDGE_SOURCES = 2u;
// Chance that a path crossing a strip continues from the edge point rather
// than straight on, when it still may.
const float EDGE_SOURCE_PROBABILITY = 0.5;
// `pending_edge` of a path whose last edge source has been applied.
const uint NO_PENDING_EDGE = 0xffffffffu;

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
    // listener or a diffuse reflection. Mirror reflections and strip
    // crossings keep it, so `distance - spreading_start` is the unfolded
    // distance that Fresnel zones and edge sources are computed with.
    float spreading_start;
    uint random_state;
    uint reflections;
    // Edge points the path has continued from.
    uint edge_sources;
    // The last edge source, whose directivity depends on the path's next
    // vertex and so waits for it: its edge index (NO_PENDING_EDGE when none),
    // the point the sound reached it from, and the edge point.
    uint pending_edge;
    vec3 pending_origin;
    vec3 pending_point;
};

// Directivity of the pending edge source toward `receiver`; one when the path
// has none.
float pendingEdgeFactor(ListenerPath path, vec3 receiver) {
    if (path.pending_edge == NO_PENDING_EDGE) {
        return 1.0;
    }
    return edgeDirectivity(
        diffraction_edges.edges[path.pending_edge], path.pending_origin, path.pending_point, receiver
    );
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
// random sign. A pending edge source sends the mirror part toward the source's
// image and the diffuse part toward the hit; the factors are its directivity
// toward each.
void connectSurfaceToSource(
    inout ListenerPath path,
    SceneMaterial material,
    vec3 normal,
    float normalization,
    float mirror_edge_factor,
    float hit_edge_factor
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
                weight_low * (normalization * mirror_edge_factor),
                weight_high * (normalization * mirror_edge_factor)
            )
        );
    }

    vec4 diffuse_low = diffuseAmplitudeLow(material);
    vec4 diffuse_high = diffuseAmplitudeHigh(material);
    if (any(greaterThan(max(diffuse_low, diffuse_high), vec4(0.0)))) {
        float cos_out = dot(to_source, normal) / source_distance;
        float lambert = sqrt(cos_out / PI) / source_distance;
        float weight = randomSign(path.random_state) * lambert * normalization * hit_edge_factor;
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

// Handles a strip crossing. The path connects the edge point beside the
// crossing to the source, then continues either straight on, or, while it may,
// from the edge point in a uniformly sampled direction as the sound that edge
// source sends on; each with its probability, divided out. A pending edge
// source sends its sound to this edge point, so the connection and a
// continuation from here take its directivity toward it; a straight
// continuation keeps it pending.
bool crossStrip(inout ListenerPath path, HitPayload hit, float normalization) {
    DiffractionEdge edge = diffraction_edges.edges[hit.data_id];
    float spreading_distance = path.distance - path.spreading_start;
    float sample_length = edgeSampleLength(edge, path.direction, spreading_distance);
    vec3 spreading_origin = path.vertex - path.direction * spreading_distance;
    vec3 edge_point = edge.start + edge.edge_dir * hit.edge_coordinates.y;
    float pending_factor = pendingEdgeFactor(path, edge_point);
    // Two edges sharing a face: the leg between them runs along it, where the
    // face doubles the pressure, and this edge source's directivity counts a
    // source on its face as doubled again. The pair counts the doubling once.
    if (path.pending_edge != NO_PENDING_EDGE
        && onEdgeFace(diffraction_edges.edges[path.pending_edge], edge_point)) {
        pending_factor *= 0.5;
    }
    if (sample_length > 0.0 && pending_factor != 0.0) {
        ListenerPath at_edge = path;
        at_edge.amplitude = scaled(path.amplitude, pending_factor);
        connectEdgeToSource(
            at_edge, edge, edge_point, spreading_origin, sample_length, normalization
        );
    }

    bool may_continue_from_edge = sample_length > 0.0 && path.edge_sources < MAX_EDGE_SOURCES;
    if (may_continue_from_edge && randomFloat(path.random_state) < EDGE_SOURCE_PROBABILITY) {
        vec3 direction = uniformSphereDirection(path.random_state);
        float theta;
        float radius;
        float axial;
        float to_origin = length(edge_point - spreading_origin);
        if (pending_factor == 0.0 || to_origin <= RAY_EPSILON
            || !edgeCoordinates(edge, edge_point + direction, theta, radius, axial)) {
            return false;
        }
        // -nu / (4 PI m) of the edge source per meter, times the edge length
        // this crossing stands for, over the 1 / (4 PI) density of the new
        // direction and the chance of taking it. The directivity and the
        // 1 / l of the next leg come at the next vertex.
        float nu = PI / edge.edge_angle_radians;
        float factor = -nu * sample_length / (to_origin * EDGE_SOURCE_PROBABILITY);
        path.amplitude = scaled(path.amplitude, pending_factor * factor);
        path.pending_edge = hit.data_id;
        path.pending_origin = spreading_origin;
        path.pending_point = edge_point;
        ++path.edge_sources;
        path.distance = path.spreading_start + to_origin;
        path.spreading_start = path.distance;
        path.vertex = edge_point;
        path.direction = direction;
        path.origin = edge_point + direction * RAY_EPSILON;
        return true;
    }
    if (may_continue_from_edge) {
        path.amplitude = scaled(path.amplitude, 1.0 / (1.0 - EDGE_SOURCE_PROBABILITY));
    }
    path.origin = path.vertex + path.direction * RAY_EPSILON;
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
    // A pending edge source sends the mirror reflection toward the source's
    // image in this surface, and everything else toward this hit. From here
    // on the path takes the latter; for a mirror continuation this treats
    // the hit as where the edge's sound goes, an approximation of its later
    // receivers along the same direction.
    vec3 image = pc.source_position - 2.0 * dot(pc.source_position - position, normal) * normal;
    float hit_edge_factor = pendingEdgeFactor(path, position);
    connectSurfaceToSource(
        path, material, normal, normalization, pendingEdgeFactor(path, image), hit_edge_factor
    );
    path.amplitude = scaled(path.amplitude, hit_edge_factor);
    path.pending_edge = NO_PENDING_EDGE;
    vec3 outgoing;
    bool diffuse;
    bool transmitted;
    if (!interactAtSurface(
        material,
        path.direction,
        normal,
        path.random_state,
        path.amplitude,
        outgoing,
        diffuse,
        transmitted
    )) {
        return false;
    }
    if (transmitted) {
        // Straight through: the unfolded path and the point its sound
        // spreads from are unchanged, as after a mirror reflection.
        path.origin = position - normal * RAY_EPSILON;
        return true;
    }
    if (diffuse) {
        path.spreading_start = path.distance;
    }
    path.direction = outgoing;
    path.origin = position + normal * RAY_EPSILON;
    return true;
}
