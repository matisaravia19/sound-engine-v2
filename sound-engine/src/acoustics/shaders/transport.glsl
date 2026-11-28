// Transport helpers issue only depth-one traversal calls. The iterative path
// loop is defined in path_loop.glsl and ray generation. Miss and closest-hit
// stages return compact data; they never continue a path or write the IR.
//
// The model: every path is connected explicitly to a point source; nothing
// has a detection volume.
// - Rays leave the listener uniformly, each carrying energy in eight octave
//   bands. `direction` always points away from the listener along the path.
// - The direct path is one exact connection.
// - At every surface hit the path is connected to the source with a visibility
//   ray, weighted by the surface's response for that direction: Lambert for
//   the scattered part, and for the specular part a Gaussian window over the
//   mirror reflection's Fresnel zone (surface.glsl). The path then continues
//   specularly or diffusely, like the response it samples.
// - Rays crossing a diffraction strip are deflected by Uncertainty-Based
//   Diffraction (UBD) about the edge, within a cone of Fresnel width along it,
//   and are connected to the source in the same way (diffraction.glsl).
// - Connections cross strips attenuated by the fraction T of UBD that is
//   too small a deflection to tell from straight; paths hitting the strip
//   connect with the rest, so the energy is counted once.
// - Deposits go to a band energy histogram; synthesis.rs turns it into a
//   pressure IR.

#include "bindings.glsl"
#include "sampling.glsl"

// True when no surface lies on the open segment between two points. Strips
// are not tested. Any hit terminates traversal and skips closest-hit shaders;
// miss index 1 selects visibility.rmiss.glsl, the only stage that clears the
// payload.
bool surfacesClear(vec3 from_point, vec3 to_point) {
    vec3 offset = to_point - from_point;
    float distance = length(offset);
    if (!finiteFloat(distance) || distance <= 2.0 * RAY_EPSILON) {
        return true;
    }
    visibility_payload.occluded = 1u;
    traceRayEXT(
        tlas,
        gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT
            | gl_RayFlagsSkipClosestHitShaderEXT,
        SURFACE_GEOMETRY_MASK,
        0,
        0,
        1,
        from_point,
        RAY_EPSILON,
        offset / distance,
        distance - RAY_EPSILON,
        1
    );
    return visibility_payload.occluded == 0u;
}

#include "deposit.glsl"
#include "surface.glsl"
#include "diffraction.glsl"
