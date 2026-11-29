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
// - Transmissive objects are closed meshes. Entering one, a path may pass
//   through with its transmitted energy, and connections through it are
//   attenuated by it; leaving it is free, so each object counts once.
// - Paths carry a pressure phase per band besides their energy, gained only
//   where a material defines one (transmission and specular reflection).
//   Interactions are sampled by energy; the phase is deterministic along a
//   path, so it rides along. Diffuse arrivals are synthesized with random
//   signs, and UBD deflection redistributes the total field's energy near an
//   edge without a separate edge wave, so neither has a phase.
// - Deposits go to a band energy histogram that also stores the
//   energy-weighted phase of coherent arrivals; synthesis.rs turns it into a
//   pressure IR.

#include "bindings.glsl"
#include "sampling.glsl"

// Returns true when the open segment from `origin` toward the source is clear
// of opaque surfaces and strips, with the per-band energy fraction that the
// transmissive surfaces on it let through and the phase they add. The caller
// is responsible for offsetting origin onto the intended side of the current
// surface.
bool traceVisibility(
    vec3 origin,
    vec3 direction,
    float distance_to_source,
    out vec4 transmittance_low,
    out vec4 transmittance_high,
    out vec4 phase_low,
    out vec4 phase_high
) {
    transmittance_low = vec4(1.0);
    transmittance_high = vec4(1.0);
    phase_low = vec4(0.0);
    phase_high = vec4(0.0);
    if (distance_to_source <= 2.0 * RAY_EPSILON) {
        return true;
    }
    // The segment counts as blocked unless visibility.rmiss.glsl clears it.
    // Without the opaque flag, surfaces run visibility.rahit.glsl: transmissive
    // ones multiply the transmittance and are ignored, any other hit stands
    // and terminates traversal. Strips are tested by their intersection shader
    // like in continuation traces, so a crossing blocks the connection.
    // Closest-hit shaders are skipped, so the hit records only matter for
    // their any-hit stage. Miss index 1 selects visibility.rmiss.glsl.
    // tmin skips the offset origin's immediate neighborhood. Reducing tmax by
    // the same tolerance prevents geometry at the source endpoint from
    // incorrectly classifying the connection as blocked.
    visibility_payload.transmittance_low = vec4(1.0);
    visibility_payload.transmittance_high = vec4(1.0);
    visibility_payload.phase_low = vec4(0.0);
    visibility_payload.phase_high = vec4(0.0);
    visibility_payload.occluded = 1u;
    traceRayEXT(
        tlas,
        gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT,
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
    transmittance_low = visibility_payload.transmittance_low;
    transmittance_high = visibility_payload.transmittance_high;
    phase_low = visibility_payload.phase_low;
    phase_high = visibility_payload.phase_high;
    return visibility_payload.occluded == 0u;
}

#include "deposit.glsl"
#include "surface.glsl"
#include "diffraction.glsl"
