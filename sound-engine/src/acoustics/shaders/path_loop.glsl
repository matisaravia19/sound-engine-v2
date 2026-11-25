// One iterative path, with a sampled straight/diffracted choice at every proxy.
// Local responses and angular sampling live in transport.glsl.
// A straight proxy crossing costs work but is not an acoustic scattering vertex.

// One listener-originated path; no deferred branch or recursive path state.
struct ListenerPath {
    // Epsilon-offset origin used only for traversal.
    vec3 origin;
    // Physical vertex used for acoustic distances, excluding numerical offsets.
    vec3 vertex;
    // Backward propagation direction, from the listener toward the next vertex.
    vec3 direction;
    // Arrival direction retained for listener-space panning.
    vec3 listener_direction;
    // Local pressure responses and sampling corrections; excludes 1/d and 4*PI/N.
    float pressure_weight;
    // Acoustic length from the listener to the current accepted vertex.
    float distance;
    // Accumulated length at the last edge bend; zero at launch. Strip capture,
    // the strip-to-edge density correction, and angular Jacobians measure from
    // this vertex, where the continuation direction was sampled. Mirror
    // reflections do not reset it because they preserve solid angle.
    // Spreading always uses the total length.
    float spreading_origin_distance;
    // Independent continuation stream; source connections do not consume it.
    uint random_state;
    // Work budget used by surfaces and all proxies, including straight crossings.
    uint interactions;
    // Distinguishes the uniform launch for projection and arrival direction.
    // Straight proxy crossings leave the physical scattering state unchanged.
    bool has_scattered;
    // The last edge bend awaits its next vertex, which completes the
    // neighbours that its knife-edge loss is evaluated between.
    bool pending_diffraction;
    // Edge of the pending bend; the remaining pending fields are valid only
    // while pending_diffraction: the incident direction and leg length (from
    // the previous edge or the listener), the edge point, and its coordinate.
    uint pending_edge_id;
    vec3 pending_incoming_direction;
    float pending_incoming_length;
    vec3 pending_edge_position;
    float pending_edge_coordinate;
    // The current segment passed straight through at least one strip, so its
    // lit-side knife-edge loss is applied once its far vertex is known.
    bool crossed_strip;
};

// A prepared physical interaction. A proxy hit is relocated before this record
// is used for source connection or direction sampling.
struct PathInteraction {
    // Surface or edge tag selecting the local response and sampler.
    uint type;
    // Material or edge index, according to type.
    uint data_id;
    // Physical surface or edge point in world meters.
    vec3 position;
    // Surface normal; unused for edge interactions.
    vec3 normal;
    // Original proxy distance to the edge, retained for kernel normalization.
    float distance_to_edge;
    // Meters along the edge from its authored start; edge interactions only.
    float edge_coordinate;
};

// Numerical truncation is shared by every walk; there is no roulette termination.
bool canTracePath(ListenerPath path) {
    return path.interactions < pc.max_bounces
        && finiteFloat(path.pressure_weight)
        && (path.pending_diffraction || abs(path.pressure_weight) >= pc.minimum_throughput)
        && finiteVector(path.origin)
        && finiteVector(path.direction)
        && path.distance + length(path.origin - path.vertex) < pc.maximum_path_length;
}

// Visibility has its own surface-only payload. This query discovers the next
// interaction and never connects to the source or continues from closest-hit.
bool traceNextInteraction(ListenerPath path, out HitPayload hit) {
    hit_payload.hit_type = HIT_NONE;
    hit_payload.t = 0.0;

    // Instance SBT offsets route surfaces and proxies to their hit records.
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
        max(pc.maximum_path_length - path.distance - length(path.origin - path.vertex), RAY_EPSILON),
        0
    );

    hit = hit_payload;
    return hit.hit_type != HIT_NONE && finiteFloat(hit.t) && hit.t >= 0.0;
}

// Relocation belongs to interaction preparation, not to the continuation
// sampler. Both the source connection and the next ray use the same edge point.
bool prepareInteraction(
    inout ListenerPath path,
    HitPayload hit,
    out PathInteraction interaction
) {
    interaction.type = hit.hit_type;
    interaction.data_id = hit.data_id;
    interaction.position = path.origin + path.direction * hit.t;
    interaction.normal = vec3(0.0);
    interaction.distance_to_edge = 0.0;
    interaction.edge_coordinate = 0.0;

    if (hit.hit_type == HIT_SURFACE) {
        interaction.normal = normalizeOrZero(hit.world_normal);
        path.distance += length(interaction.position - path.vertex);
        return path.distance <= pc.maximum_path_length;
    }

    if (hit.hit_type != HIT_DIFFRACTION_EDGE) {
        return false;
    }

    DiffractionEdge edge = diffraction_edges.edges[hit.data_id];
    float proxy_leg_length = length(interaction.position - path.vertex);
    interaction.position = edge.start + hit.edge_coordinates.y * edge.edge_dir;
    interaction.distance_to_edge = hit.edge_coordinates.x;
    interaction.edge_coordinate = hit.edge_coordinates.y;

    vec3 edge_leg = interaction.position - path.vertex;
    float edge_leg_length = length(edge_leg);
    if (edge_leg_length <= RAY_EPSILON) {
        return false;
    }

    // Moving the hit from the strip point P to the edge point E changes the
    // distance from the vertex where the direction was sampled, so the
    // projected density changes by the cube of the distance ratio. Distances
    // are unfolded through mirror reflections, which preserve solid angle.
    float sampled_distance = path.distance - path.spreading_origin_distance;
    float density_ratio = (sampled_distance + proxy_leg_length)
        / (sampled_distance + edge_leg_length);
    path.pressure_weight *= density_ratio * density_ratio * density_ratio;

    path.direction = edge_leg / edge_leg_length;
    path.distance += edge_leg_length;

    // The proxy leg may be clear while the relocated physical leg is blocked.
    if (path.distance > pc.maximum_path_length
        || !traceVisibility(path.vertex, path.direction, edge_leg_length)) {
        return false;
    }

    if (!path.has_scattered) {
        path.listener_direction = path.direction;
    }

    return true;
}

// Both local evaluators use surface-only visibility. A blocked connection does
// not terminate the path: its independently sampled continuation can survive.
void connectInteractionToSource(
    ListenerPath path,
    PathInteraction interaction,
    float normalization
) {
    if (interaction.type == HIT_SURFACE) {
        connectSurfaceToSource(
            interaction.position,
            path.direction,
            interaction.normal,
            scene_materials.materials[interaction.data_id],
            path.distance,
            path.spreading_origin_distance,
            path.pressure_weight,
            normalization,
            path.listener_direction
        );
    } else {
        connectDiffractionToSource(
            diffraction_edges.edges[interaction.data_id],
            interaction.data_id,
            interaction.position,
            interaction.edge_coordinate,
            path.direction,
            interaction.distance_to_edge,
            path.distance,
            path.spreading_origin_distance,
            path.pressure_weight,
            normalization,
            path.listener_direction
        );
    }
}

// Only the local sampler differs by interaction type. Position, epsilon offset
// and path-state updates are shared; no distance is added a second time here.
bool continuePath(inout ListenerPath path, PathInteraction interaction) {
    vec3 direction;
    bool sampled;

    if (interaction.type == HIT_SURFACE) {
        sampled = sampleSurfaceContinuation(
            scene_materials.materials[interaction.data_id],
            path.direction,
            interaction.normal,
            path.random_state,
            path.pressure_weight,
            direction
        );
    } else {
        sampled = sampleDiffractionContinuation(
            diffraction_edges.edges[interaction.data_id],
            interaction.position,
            path.direction,
            interaction.distance_to_edge,
            path.distance - path.spreading_origin_distance,
            path.random_state,
            path.pressure_weight,
            direction
        );
    }

    if (!sampled) {
        return false;
    }

    if (interaction.type == HIT_DIFFRACTION_EDGE) {
        path.pending_diffraction = true;
        path.pending_edge_id = interaction.data_id;
        path.pending_incoming_direction = path.direction;
        path.pending_incoming_length = path.distance - path.spreading_origin_distance;
        path.pending_edge_position = interaction.position;
        path.pending_edge_coordinate = interaction.edge_coordinate;
        path.spreading_origin_distance = path.distance;
    }

    path.origin = interaction.position + direction * RAY_EPSILON;
    path.vertex = interaction.position;
    path.direction = direction;

    return finiteVector(path.origin) && finiteFloat(path.distance);
}

// Select one entire edge event, including its source connection. Applying the
// inverse probability before that connection weights both local and future
// contributions. Every proxy uses the same choice within the shared budget.
bool sampleDiffractionEvent(inout ListenerPath path, HitPayload hit) {
    DiffractionEdge edge = diffraction_edges.edges[hit.data_id];
    // A wedge of PI or less is a plane continuation with no shadow; its strip
    // only costs an interaction and never bends a path.
    if (edge.edge_angle_radians <= PI + DIRECTION_EPSILON) {
        return false;
    }
    vec3 edge_position = edge.start + hit.edge_coordinates.y * edge.edge_dir;
    vec3 incident_leg = edge_position - path.vertex;
    float incident_length = length(incident_leg);
    float capture_weight = diffractionEdgeCapture(
        edge,
        normalizeOrZero(incident_leg),
        hit.edge_coordinates.x,
        path.distance - path.spreading_origin_distance + incident_length
    );

    // Thin proxies have few hits but a large capture weight. Spend more of
    // those hits on diffraction, retaining both events with bounded variance.
    // This is proposal importance only: each chosen event divides by its PDF.
    if (capture_weight <= 0.0) {
        return false;
    }

    float diffraction_probability = clamp(capture_weight / (1.0 + capture_weight), 0.05, 0.95);
    bool diffract = randomFloat(path.random_state) < diffraction_probability;
    float probability = diffract ? diffraction_probability : 1.0 - diffraction_probability;
    path.pressure_weight /= probability;
    return diffract;
}

// Advance traversal without bending the acoustic path or inserting an IR
// contribution at a transparent proxy. Retaining the physical vertex preserves
// length, first-edge projection and visibility across multiple straight passes.
bool passThroughProxy(inout ListenerPath path, HitPayload hit) {
    vec3 position = path.origin + path.direction * hit.t;
    path.origin = position + path.direction * RAY_EPSILON;
    return canTracePath(path);
}

// Each accepted hit consumes the shared cost budget before either edge choice.
// The final scattering vertex still connects to the source; a final straight
// crossing cannot reach a later surface. Every continuation sees both masks.
bool tracePathStep(inout ListenerPath path, float normalization) {
    if (!canTracePath(path)) {
        return false;
    }

    HitPayload hit;
    if (!traceNextInteraction(path, hit)) {
        return false;
    }

    ++path.interactions;

    if (hit.hit_type == HIT_DIFFRACTION_EDGE && !sampleDiffractionEvent(path, hit)) {
        path.crossed_strip = true;
        return passThroughProxy(path, hit);
    }

    PathInteraction interaction;
    if (!prepareInteraction(path, hit, interaction)) {
        return false;
    }

    // Lit-side knife-edge loss of the leg just completed. The hit was copied
    // above, so this strip-only trace may reuse the continuation payload. A
    // relocated edge leg is a new segment, so it is always checked.
    if (path.crossed_strip || interaction.type == HIT_DIFFRACTION_EDGE) {
        uint ignored_edge = interaction.type == HIT_DIFFRACTION_EDGE
            ? interaction.data_id
            : NO_EDGE;
        path.pressure_weight *= segmentEdgeTransmittance(
            path.vertex,
            interaction.position,
            ignored_edge
        );
        path.crossed_strip = false;
    }

    // The previous bend's next vertex is now known, so its knife-edge loss is
    // evaluated between its neighbours, as in Epstein-Peterson multiple-edge
    // diffraction. A bend the edge does not shadow carries no field because
    // the clear straight path already holds it, so the walk ends there.
    if (path.pending_diffraction) {
        float factor = diffractionPressureFactor(
            diffraction_edges.edges[path.pending_edge_id],
            path.pending_edge_coordinate,
            path.pending_edge_position,
            path.pending_incoming_direction,
            path.pending_incoming_length,
            interaction.position
        );
        if (factor <= 0.0) {
            return false;
        }
        path.pressure_weight *= factor;
        path.pending_diffraction = false;
    }

    connectInteractionToSource(path, interaction, normalization);
    path.has_scattered = true;

    if (path.interactions >= pc.max_bounces || !continuePath(path, interaction)) {
        return false;
    }

    return true;
}
