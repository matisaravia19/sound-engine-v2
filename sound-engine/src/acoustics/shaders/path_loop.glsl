// One listener-originated path, traced iteratively. Local responses live in
// surface.glsl and diffraction.glsl; deposition in deposit.glsl.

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
    // Solid angle this path stands for at the point its sound last spread
    // from: 4*PI/N at the listener, one over the picked direction's density
    // after a diffuse reflection (one path leaves that point).
    // Kept like `spreading_start`; it sizes the path's footprint for the
    // mirror window (specularWeights).
    float ray_solid_angle;
    uint random_state;
    // Interactions so far: surface reflections and bends (going straight
    // through a strip is free).
    uint reflections;
    // Pending bend: unfolded length from the spreading origin to the edge
    // point the path bent at, zero if it has not bent since its last
    // interaction. The bent piece's size and pressure depend on how far past
    // the edge it is (edgeBendSettle), so they are fixed at its next
    // interaction.
    float bend_to_edge;
    // The pending bend's distance between the path's line and the edge line.
    float bend_passing;
    // The edge point the path last bent at, and the normal of that edge's
    // shadow boundary plane (through the edge and the unbent direction),
    // pointing to the side the path turned to.
    vec3 bend_point;
    vec3 bend_side;
    // Weight on pressure every arrival of the path takes for the listener
    // directions it stands for: 4*PI/N while its wave is ordered, so that
    // pieces adding in phase sum to the whole. A diffuse reflection starts a
    // disordered wave, whose random-sign pieces add only in energy, and sets
    // it to the square root of 4*PI/N, each piece's share in energy. Mirrors,
    // transmissions and bends keep it.
    float deposit_weight;
};

// Capacity of the list of branches waiting to be traced, set by the host to
// twice the bounce limit: branches run newest first, and each interaction
// (a surface reflection or a bend) sets aside at most two (passing through
// and diffuse at a surface; going straight at a strip), so the list holds at
// most two per interaction of the chain being traced and never fills up. A
// path going straight through a strip is resumed only after its bent piece
// is done.
layout(constant_id = 0) const uint BRANCH_CAPACITY = 2u;

// Branches this invocation has set aside, newest last. Shader globals are
// private to the invocation.
ListenerPath waiting_branches[BRANCH_CAPACITY];
uint waiting_count = 0u;

// Seeds that give a set-aside branch its own random stream.
const uint THROUGH_STREAM = 0x5bd1e995u;
const uint DIFFUSE_STREAM = 0x27d4eb2du;
const uint BEND_STREAM = 0x165667b1u;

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

// Directions each listener ray stands for: 4*PI/N.
float listenerMeasure() {
    return 4.0 * PI / float(pc.listener_ray_count);
}

bool canTracePath(ListenerPath path) {
    return finiteAmplitude(path.amplitude)
        && strongestPower(path.amplitude) >= pc.minimum_throughput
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

// Fixes a pending bend at the path's first interaction after it: from here
// on the bent piece is an ordinary ray from its spreading origin, with the
// solid angle its slice of the bent wave really covers here and the pressure
// that slice carries (edgeBendSettle).
void settleBend(inout ListenerPath path) {
    if (path.bend_to_edge <= 0.0) {
        return;
    }
    float bend[BAND_COUNT];
    float widening;
    edgeBendSettle(
        path.bend_passing,
        path.bend_to_edge,
        path.distance - path.spreading_start - path.bend_to_edge,
        path.ray_solid_angle,
        bend,
        widening
    );
    path.amplitude = scaled(path.amplitude, bend);
    path.ray_solid_angle *= widening;
    path.bend_to_edge = 0.0;
}

// Connects a surface hit to the source through both parts of its response:
// the specular Fresnel window, at the mirror path's length and phase and with
// the reflection at the mirror path's angle, and the Lambert lobe,
// sqrt(s |R_in| |R_out| cos / PI) / d, at its own route's length with a
// random sign. `incident` is the response at the path's own incidence angle.
// The lobe starts a disordered wave, so it takes the weight of one (see
// `deposit_weight`), whatever wave reached the surface.
void connectSurfaceToSource(
    inout ListenerPath path,
    SceneMaterial material,
    vec3 normal,
    SurfaceResponse incident
) {
    vec3 to_source = pc.source_position - path.vertex;
    float source_distance = length(to_source);
    if (source_distance <= RAY_EPSILON || dot(to_source, normal) <= 0.0) {
        return;
    }
    vec3 origin = path.vertex + normal * RAY_EPSILON;

    float weights[BAND_COUNT];
    float mirror_length;
    float mirror_cosine;
    specularWeights(
        path.vertex,
        normal,
        path.direction,
        path.distance - path.spreading_start,
        path.ray_solid_angle,
        weights,
        mirror_length,
        mirror_cosine
    );
    if (anyPositive(weights)) {
        BandAmplitude mirror = specularAmplitude(
            material,
            surfaceResponse(material, mirror_cosine).reflection
        );
        connectToSource(
            path,
            origin,
            path.spreading_start + mirror_length,
            scaled(scaled(multiplied(path.amplitude, mirror), weights), path.deposit_weight)
        );
    }

    float cos_out = dot(to_source, normal) / source_distance;
    float diffuse[BAND_COUNT];
    diffuseAmplitude(
        material,
        incident.reflection,
        surfaceResponse(material, cos_out).reflection,
        diffuse
    );
    if (anyPositive(diffuse)) {
        float lambert = sqrt(cos_out / PI) / source_distance;
        float weight = randomSign(path.random_state) * lambert * sqrt(listenerMeasure());
        connectToSource(
            path,
            origin,
            path.distance + source_distance,
            scaled(scaled(path.amplitude, diffuse), weight)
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
    float sample_length
) {
    float to_origin;
    float to_source;
    // The meters of edge this crossing's tube covers, over which the edge's
    // directivity is averaged.
    float window = sample_length * path.ray_solid_angle;
    float weight = edgeSourceWeight(
        edge,
        spreading_origin,
        edge_point,
        pc.source_position,
        window,
        to_origin,
        to_source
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
        scaled(path.amplitude, weight * sample_length * path.deposit_weight)
    );
}

// Handles a strip crossing. The edge point beside it is connected to the
// source (the first-order edge sound), then the path splits: it goes
// straight on with factor 1, and its piece of wavefront also bends around the
// edge (diffraction.glsl), turned by the angle for how close the path passed
// the edge, toward the edge or away from it with even chance, starting from
// the edge point, carrying every band with its own share. Going straight is
// free: it neither counts toward the bounce limit nor stops at it; a bend
// counts as an interaction.
bool crossStrip(
    inout ListenerPath path,
    HitPayload hit,
    bool just_bent
) {
    DiffractionEdge edge = diffraction_edges.edges[hit.data_id];
    path.origin = path.vertex + path.direction * RAY_EPSILON;
    float spreading_distance = path.distance - path.spreading_start;
    float sample_length = edgeSampleLength(
        edge,
        path.direction,
        spreading_distance,
        path.ray_solid_angle,
        hit.edge_coordinates.x
    );
    vec3 spreading_origin = path.vertex - path.direction * spreading_distance;
    vec3 edge_point = edge.start + edge.edge_dir * hit.edge_coordinates.y;
    // A piece that just bent stands for the bent wave on its own side of the
    // previous edge's shadow boundary (where the bent wave has its sign); an
    // edge point beyond that boundary hears the other side, which other
    // pieces carry.
    bool same_side = !just_bent || dot(edge_point - path.bend_point, path.bend_side) > 0.0;
    if (sample_length > 0.0 && same_side) {
        connectEdgeToSource(path, edge, edge_point, spreading_origin, sample_length);
    }

    if (path.reflections >= pc.max_bounces) {
        return true;
    }
    // How close the path's line passes the edge line, and which way of
    // turning around the edge axis turns it toward the edge.
    vec3 across_both = cross(path.direction, edge.edge_dir);
    float across_length = length(across_both);
    if (across_length <= DIRECTION_EPSILON) {
        return true;
    }
    float passing = abs(dot(path.vertex - edge_point, across_both)) / across_length;
    float angle = edgeBendAngle(passing);
    // Pieces passing so close that they would turn half a turn or more only
    // reach into the wedge.
    if (!(angle < PI)) {
        return true;
    }
    vec3 toward_edge = edge_point - path.vertex;
    toward_edge -= dot(toward_edge, path.direction) * path.direction;
    vec3 across = path.direction - dot(path.direction, edge.edge_dir) * edge.edge_dir;
    float toward = dot(cross(edge.edge_dir, across), toward_edge) >= 0.0 ? 1.0 : -1.0;
    // Even chance, no reweighting: half the pieces turn toward the edge into
    // its shadow (adding sound), half away from it (taking from the lit side),
    // so the bent sound is continuous at the shadow boundary.
    float side = randomFloat(path.random_state) < 0.5 ? 1.0 : -1.0;
    vec3 direction = turnedAroundEdge(path.direction, edge.edge_dir, side * toward * angle);
    if (!finiteVector(direction) || !foldedIntoAir(edge, direction)) {
        return true;
    }
    float to_edge = length(edge_point - spreading_origin);
    ListenerPath piece = path;
    piece.amplitude = scaled(path.amplitude, side);
    piece.direction = direction;
    // Bent sound leaves from the edge itself. The spreading origin and the
    // piece's solid angle are kept until its next interaction, where
    // edgeBendSettle gives the size and pressure of its slice of the bent
    // wave.
    piece.vertex = edge_point;
    piece.origin = edge_point + (edge.bisector_dir + direction) * RAY_EPSILON;
    piece.distance = path.spreading_start + to_edge;
    piece.bend_to_edge = max(to_edge, RAY_EPSILON);
    piece.bend_passing = passing;
    piece.bend_point = edge_point;
    vec3 boundary_normal = normalizeOrZero(cross(edge.edge_dir, path.direction));
    piece.bend_side = dot(boundary_normal, direction) >= 0.0 ? boundary_normal : -boundary_normal;
    piece.reflections = path.reflections + 1u;
    piece.random_state = hashState(path.random_state ^ BEND_STREAM);
    // Straight is taken after the bent piece is done.
    setAside(path);
    path = piece;
    return true;
}

// Continues a path past a surface it entered, `normal` facing it, by
// splitting it: the part passing through (on a transmissive object) and the
// mirror part always go on, each with exactly its own factor at the path's
// incidence angle (`incident`, see the known limitation in surface.glsl);
// the diffuse part is set aside with a chance
// equal to its share (diffuseShare), its factor over the square root of that
// chance and a random sign: it adds in energy, which one pick at chance p
// must carry 1 / p of. The path itself goes on as the mirror part, and stops
// if the surface has none.
bool continueFromSurface(
    inout ListenerPath path,
    SceneMaterial material,
    vec3 normal,
    vec3 position,
    SurfaceResponse incident
) {
    if (isTransmissive(material)) {
        // Straight through: the unfolded path and the point its sound
        // spreads from are unchanged, as after a mirror reflection.
        ListenerPath through = path;
        through.amplitude = multiplied(path.amplitude, incident.transmission);
        through.origin = position - normal * RAY_EPSILON;
        through.random_state = hashState(path.random_state ^ THROUGH_STREAM);
        setAside(through);
    }

    float diffuse_share = diffuseShare(material, path.amplitude, incident.reflection);
    if (diffuse_share > 0.0 && randomFloat(path.random_state) < diffuse_share) {
        ListenerPath diffuse = path;
        diffuse.random_state = hashState(path.random_state ^ DIFFUSE_STREAM);
        vec3 direction = cosineHemisphereDirection(normal, diffuse.random_state);
        float cos_out = dot(direction, normal);
        if (finiteVector(direction) && cos_out > 0.0) {
            float factors[BAND_COUNT];
            diffuseAmplitude(
                material,
                incident.reflection,
                surfaceResponse(material, cos_out).reflection,
                factors
            );
            diffuse.amplitude = scaled(
                scaled(diffuse.amplitude, factors),
                randomSign(diffuse.random_state) / sqrt(diffuse_share)
            );
            diffuse.deposit_weight = sqrt(listenerMeasure());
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

    BandAmplitude mirror = specularAmplitude(material, incident.reflection);
    if (!(strongestPower(mirror) > 0.0)) {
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
bool tracePathStep(inout ListenerPath path) {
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
    // A bent piece becomes an ordinary ray at its first interaction after the
    // bend.
    bool just_bent = path.bend_to_edge > 0.0;
    settleBend(path);

    if (hit.hit_type == HIT_DIFFRACTION_EDGE) {
        return crossStrip(path, hit, just_bent);
    }

    vec3 normal = normalizeOrZero(hit.world_normal);
    SceneMaterial material = loadMaterial(hit.data_id);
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
    SurfaceResponse incident = surfaceResponse(material, dot(path.direction, normal));
    connectSurfaceToSource(path, material, normal, incident);
    // Past the limit no branch could interact, and so add anything, again.
    if (path.reflections >= pc.max_bounces) {
        return false;
    }
    return continueFromSurface(path, material, normal, position, incident);
}
