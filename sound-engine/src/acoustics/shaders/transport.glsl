// Transport helpers issue only depth-one traversal calls. The iterative path
// loop is defined in path_loop.glsl and ray generation. Miss and closest-hit
// stages return compact data; they never continue a path or write the IR.
//
// The model, in order of a path's life:
// - Rays leave the listener uniformly, each carrying energy in eight octave
//   bands. `direction` always points away from the listener along the path.
// - Surfaces absorb energy and reflect either specularly or diffusely
//   (Lambert), choosing diffuse with probability equal to the scattering.
// - Rays crossing a diffraction strip are deflected by Uncertainty-Based
//   Diffraction (UBD): the closer they pass the edge, relative to each band's
//   wavelength, the wider the deflection.
// - The source is a small sphere. A ray crossing it deposits its energy,
//   weighted by its chord length, into a band energy histogram. synthesis.rs
//   then turns the histogram into a pressure IR. At each deflection the energy
//   UBD sends straight into the sphere is also added directly (next-event
//   estimation), since a sampled deflection rarely hits it.
// - The direct path is evaluated exactly once instead of by rays, unless it
//   passes near an edge, where rays carry it so its deflection is included.

#include "bindings.glsl"
#include "sampling.glsl"

// Returns true when the open segment from `origin` toward the source is clear.
// The caller is responsible for offsetting origin onto the intended side of the
// current surface.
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

// True when the open segment crosses any diffraction strip. Strips of flat
// wedges never report hits (see strip.rint.glsl), so only real edges count.
// This writes `hit_payload`, so it must not run while a continuation hit is unread.
bool segmentCrossesStrip(vec3 from_point, vec3 to_point) {
    vec3 segment = to_point - from_point;
    float segment_length = length(segment);
    if (!finiteFloat(segment_length) || segment_length <= 2.0 * RAY_EPSILON) {
        return false;
    }
    hit_payload.hit_type = HIT_NONE;
    // Miss record 0 reports HIT_NONE; strip instances route to the strip
    // closest-hit, which runs for the first accepted crossing.
    traceRayEXT(
        tlas,
        gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
        DIFFRACTION_STRIP_MASK,
        0,
        0,
        0,
        from_point,
        RAY_EPSILON,
        segment / segment_length,
        segment_length - RAY_EPSILON,
        0
    );
    return hit_payload.hit_type == HIT_DIFFRACTION_EDGE;
}

#include "deposit.glsl"
#include "surface.glsl"
#include "diffraction.glsl"
