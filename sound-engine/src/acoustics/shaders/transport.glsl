// Transport helpers issue only depth-one traversal calls. The iterative path
// loop and branch policy are defined in path_loop.glsl and ray generation.
// Miss and closest-hit stages return compact data; they never continue a path
// or write the IR. These helpers evaluate local responses and sampling weights;
// the caller owns accumulated path state and termination.
//
// Direction convention:
// - `direction` points away from the listener along the backward-traced path.
// - `incoming_direction` is that same listener-to-vertex direction at a hit.
// - `source_direction` points from the current vertex toward the source.
// - `initial_direction` is retained for listener-space panning even after bends.
//
// Paths carry pressure. Spreading is always 1/total_length over the whole
// unfolded path, including paths bent at edges, and acoustic delay uses the
// same total length. Diffraction contributes a knife-edge pressure factor, the
// square root of its energy loss; its strip capture measure only converts
// listener solid angle to edge length and stays linear, like every other
// Monte Carlo measure, density and sampling weight.
// Angular Jacobians still restart at an edge, because continuation directions
// are sampled there. Initial spherical normalization is applied once.
// Mixed surface/edge paths retain the finite-lobe surface approximation.

#include "bindings.glsl"
#include "sampling.glsl"

// Returns true when the open segment from `origin` to the source is clear.
// The caller is responsible for offsetting origin onto the intended side of the
// current surface or edge.
bool traceVisibility(vec3 origin, vec3 direction, float distance_to_source) {
    if (distance_to_source <= 2.0 * RAY_EPSILON) {
        return true;
    }
    // The segment counts as blocked unless visibility.rmiss.glsl clears it.
    // Any hit terminates traversal and skips closest-hit shaders, so visibility
    // needs no hit record of its own: the SBT offset is irrelevant and stays 0.
    // The surface-only mask excludes diffraction strips, which are not occluders.
    // Miss index 1 selects visibility.rmiss.glsl.
    // tmin skips the offset origin's immediate neighborhood. Reducing tmax by
    // the same tolerance prevents geometry at the source endpoint from
    // incorrectly classifying the connection as blocked.
    visibility_payload.occluded = 1u;
    traceRayEXT(
        tlas,
        gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT
            | gl_RayFlagsSkipClosestHitShaderEXT,
        SURFACE_GEOMETRY_MASK,
        0,
        0,
        1,
        origin,
        RAY_EPSILON,
        direction,
        max(distance_to_source - RAY_EPSILON, RAY_EPSILON),
        1
    );
    return visibility_payload.occluded == 0u;
}

// -----------------------------------------------------------------------------
// Knife-edge diffraction loss
// -----------------------------------------------------------------------------
//
// Diffraction is modeled as a smooth attenuation of the total field rather
// than as a separate additive edge term. Every path passing near an edge is
// scaled by the knife-edge pressure factor of its Fresnel-Kirchhoff parameter
// nu = +-2 sqrt(delta / lambda), where delta is the detour through the edge.
// nu < 0 when the straight path clears the edge (lit) and nu > 0 when the edge
// blocks it (shadow). Clear straight segments carry the lit-side factor, and
// edge-bent paths carry the shadow-side factor, so exactly one of them carries
// the field at any receiver and the level is continuous at the shadow boundary.
// The ITU curve is an energy loss; pressure paths use its square root.

// Sentinel for segment traces that do not start at an edge.
const uint NO_EDGE = 0xffffffffu;
// A segment crossing more strips than this keeps the factors found so far.
const int MAX_STRIP_CROSSINGS = 8;

// Energy fraction remaining after knife-edge diffraction, using the ITU-R
// P.526 approximation J(nu) = 6.9 + 20 log10(sqrt((nu - 0.1)^2 + 1) + nu - 0.1)
// dB. J reaches 0 dB at nu = -0.78 and about 6 dB (one quarter) at nu = 0.
float knifeEdgeEnergyFactor(float nu) {
    if (!finiteFloat(nu) || nu <= -0.78) {
        return 1.0;
    }
    float shifted = nu - 0.1;
    float loss_db = 6.9 + 20.0 * log(sqrt(shifted * shifted + 1.0) + shifted) / log(10.0);
    return clamp(pow(10.0, -loss_db / 10.0), 0.0, 1.0);
}

// Geometry of the shortest path from `from_point` to `to_point` through the
// infinite line containing `edge`. The stationary point equalizes the angles
// to the edge, so its axial coordinate interpolates the endpoints' axial
// coordinates by their perpendicular distances. `detour` is that path's
// excess length over the straight line, and `edge_t` is measured from the
// authored edge start like the strip's own coordinate.
void edgeStationaryPath(
    DiffractionEdge edge,
    vec3 from_point,
    vec3 to_point,
    out float edge_t,
    out float from_distance,
    out float to_distance,
    out float detour
) {
    float from_axial = dot(from_point - edge.start, edge.edge_dir);
    float to_axial = dot(to_point - edge.start, edge.edge_dir);
    float from_radius = length(from_point - edge.start - from_axial * edge.edge_dir);
    float to_radius = length(to_point - edge.start - to_axial * edge.edge_dir);
    float radius_sum = from_radius + to_radius;
    edge_t = radius_sum > DIRECTION_EPSILON
        ? from_axial + (to_axial - from_axial) * from_radius / radius_sum
        : from_axial;
    vec3 stationary = edge.start + edge_t * edge.edge_dir;
    from_distance = length(from_point - stationary);
    to_distance = length(to_point - stationary);
    detour = max(from_distance + to_distance - length(to_point - from_point), 0.0);
}

// Lit-side pressure factor for a clear segment passing the given edge: the
// square root of the knife-edge energy loss. The stationary point is clamped
// to the finite edge, so a segment passing beyond an edge end is attenuated by
// the nearest real edge point.
float litEdgePressureFactor(DiffractionEdge edge, vec3 from_point, vec3 to_point) {
    // A wedge of PI or less has no exterior shadow (a flat proxy is a plane
    // continuation), so nothing obstructs a passing path.
    if (edge.edge_angle_radians <= PI + DIRECTION_EPSILON) {
        return 1.0;
    }
    float edge_t;
    float from_distance;
    float to_distance;
    float detour;
    edgeStationaryPath(edge, from_point, to_point, edge_t, from_distance, to_distance, detour);
    if (edge_t < 0.0 || edge_t > edge.edge_length) {
        vec3 clamped = edge.start + clamp(edge_t, 0.0, edge.edge_length) * edge.edge_dir;
        detour = max(
            length(clamped - from_point) + length(to_point - clamped)
                - length(to_point - from_point),
            0.0
        );
    }
    float nu = -2.0 * sqrt(detour / max(pc.diffraction_wavelength, RAY_EPSILON));
    return sqrt(knifeEdgeEnergyFactor(nu));
}

// Product of lit-side pressure factors for every diffraction strip crossed by the open
// segment from `from_point` to `to_point`. The caller has established, or will
// establish, that the segment is clear of surfaces; this trace sees strips only.
// Each crossing is found by a closest-hit trace restarted past the previous
// one, so this clobbers `hit_payload` and must not run while a continuation
// hit is still unread. `ignored_edge` excludes the edge a segment starts on.
float segmentEdgeTransmittance(vec3 from_point, vec3 to_point, uint ignored_edge) {
    vec3 segment = to_point - from_point;
    float segment_length = length(segment);
    if (!finiteFloat(segment_length) || segment_length <= 2.0 * RAY_EPSILON) {
        return 1.0;
    }
    vec3 direction = segment / segment_length;
    float transmittance = 1.0;
    float t_min = RAY_EPSILON;
    for (int crossing = 0; crossing < MAX_STRIP_CROSSINGS; ++crossing) {
        hit_payload.hit_type = HIT_NONE;
        // Miss record 0 reports HIT_NONE; strip instances route to the strip
        // closest-hit, which reports the edge index and its edge coordinates.
        traceRayEXT(
            tlas,
            gl_RayFlagsOpaqueEXT,
            DIFFRACTION_STRIP_MASK,
            0,
            0,
            0,
            from_point,
            t_min,
            direction,
            max(segment_length - RAY_EPSILON, t_min),
            0
        );
        if (hit_payload.hit_type != HIT_DIFFRACTION_EDGE || !finiteFloat(hit_payload.t)) {
            break;
        }
        uint edge_id = hit_payload.data_id;
        t_min = hit_payload.t + RAY_EPSILON;
        if (edge_id != ignored_edge) {
            transmittance *= litEdgePressureFactor(
                diffraction_edges.edges[edge_id],
                from_point,
                to_point
            );
        }
        if (t_min >= segment_length - RAY_EPSILON) {
            break;
        }
    }
    return transmittance;
}

#include "deposit.glsl"
#include "surface.glsl"
#include "diffraction.glsl"
