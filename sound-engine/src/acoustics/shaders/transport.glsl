// Transport helpers issue only depth-one traversal calls. The iterative path
// loop is defined in path_loop.glsl and ray generation. Miss and closest-hit
// stages return compact data; they never continue a path or write the IR.
//
// The model: every path carries a complex pressure amplitude per octave band,
// every interaction changes it, and every arrival is added into the IR at its
// delay. Nothing has a detection volume; the point source is reached by
// explicit connections.
// - Rays leave the listener uniformly, each with amplitude one in every band.
//   `direction` always points away from the listener along the path.
// - The direct path is one exact visibility test.
// - At every surface hit the path is connected to the source with a visibility
//   ray: the specular part through a lobe of directions over the mirror
//   reflection's Fresnel zone, never narrower than the path itself, deposited
//   at the mirror path's length, and the
//   diffuse part through the Lambert lobe, at the length of its own route with
//   a random sign. The path then splits: its mirror part and, through a
//   transmissive object, the part passing through always go on with their
//   own factors; a diffuse branch is sampled. Branches wait in a short list
//   and are traced newest first.
// - Transmissive objects are closed meshes. Entering one, a path may pass
//   through with its transmission factor, and connections through it take
//   that factor; leaving it is free, so each object counts once.
// - Diffraction strips only find edges. A path crossing one picks the edge
//   point beside the crossing and connects it to the source as a secondary
//   source of the Biot-Tolstoy-Medwin edge model (diffraction.glsl). It then
//   splits: it goes straight on unchanged (free: it does not count toward
//   the bounce limit), and its piece of wavefront bends around the edge by an
//   angle set by how close it passed, as one bent piece that carries every
//   band with its own share and at most half of the path's sound.
// - Deposits go to a complex amplitude histogram; synthesis.rs turns it into
//   a pressure IR.

#include "bindings.glsl"
#include "sampling.glsl"

// Returns true when the open segment from `origin` toward the source is clear
// of opaque surfaces, with the pressure factor of the transmissive surfaces on
// it. The caller is responsible for offsetting origin onto the intended side
// of the current surface.
bool traceVisibility(
    vec3 origin,
    vec3 direction,
    float distance_to_source,
    out BandAmplitude transmittance
) {
    transmittance = realAmplitude(vec4(1.0), vec4(1.0));
    if (distance_to_source <= 2.0 * RAY_EPSILON) {
        return true;
    }
    // The segment counts as blocked unless visibility.rmiss.glsl clears it.
    // Without the opaque flag, surfaces run visibility.rahit.glsl: transmissive
    // ones multiply the transmittance and are ignored, any other hit stands
    // and terminates traversal. Strips are masked out: they are not obstacles.
    // Closest-hit shaders are skipped, so the hit records only matter for
    // their any-hit stage. Miss index 1 selects visibility.rmiss.glsl.
    // tmin skips the offset origin's immediate neighborhood. Reducing tmax by
    // the same tolerance prevents geometry at the source endpoint from
    // incorrectly classifying the connection as blocked.
    visibility_payload.transmittance = realAmplitude(vec4(1.0), vec4(1.0));
    visibility_payload.occluded = 1u;
    traceRayEXT(
        tlas,
        gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT,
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
    transmittance = visibility_payload.transmittance;
    return visibility_payload.occluded == 0u;
}

#include "deposit.glsl"
#include "surface.glsl"
#include "diffraction.glsl"
