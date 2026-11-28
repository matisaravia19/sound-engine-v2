// Transport helpers issue only depth-one traversal calls. The iterative path
// loop is defined in path_loop.glsl and ray generation. Miss and closest-hit
// stages return compact data; they never continue a path or write the IR.
//
// The model: every path is connected explicitly to a point source; nothing
// has a detection volume.
// - Rays leave the listener uniformly, each carrying energy in eight octave
//   bands. `direction` always points away from the listener along the path.
// - The direct path is one exact visibility test.
// - At every surface hit the path is connected to the source with a visibility
//   ray, weighted by the surface's response for that direction: Lambert for
//   the scattered part, and for the specular part a Gaussian window over the
//   mirror reflection's Fresnel zone (surface.glsl). The path then continues
//   specularly or diffusely, like the response it samples.
// - Rays crossing a diffraction strip are deflected by Uncertainty-Based
//   Diffraction (UBD) about the edge, within a cone of Fresnel width along it,
//   and are connected to the source in the same way (diffraction.glsl).
// - Connections crossing a strip are blocked: the paths that cross it and are
//   deflected carry that energy, so it is counted once.
// - Deposits go to a band energy histogram; synthesis.rs turns it into a
//   pressure IR.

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
    // Strips are tested by their intersection shader like in continuation
    // traces, so a crossing blocks the connection. Miss index 1 selects
    // visibility.rmiss.glsl.
    // tmin skips the offset origin's immediate neighborhood. Reducing tmax by
    // the same tolerance prevents geometry at the source endpoint from
    // incorrectly classifying the connection as blocked.
    visibility_payload.occluded = 1u;
    traceRayEXT(
        tlas,
        gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT
            | gl_RayFlagsSkipClosestHitShaderEXT,
        CONTINUATION_GEOMETRY_MASK,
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

#include "deposit.glsl"
#include "surface.glsl"
#include "diffraction.glsl"
