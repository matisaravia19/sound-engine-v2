// Shared by ray generation and every hit/miss stage. Declarations at each
// call site choose outgoing or incoming payload storage and its location.

#include "amplitude.glsl"

const uint HIT_NONE = 0;
const uint HIT_SURFACE = 1;
const uint HIT_DIFFRACTION_EDGE = 2;

struct HitPayload {
    // HIT_NONE terminates continuation without reading the remaining fields.
    uint hit_type;
    // Parametric distance along the current world-space ray.
    float t;
    // Edge hits: perpendicular distance to the edge and meters along it.
    vec2 edge_coordinates;
    // Surface hits: world-space outward normal of the triangle's winding.
    vec3 world_normal;
    // Material index for a surface or edge index for a diffraction proxy.
    uint data_id;
};

struct VisibilityPayload {
    // Complex pressure factor of the transmissive surfaces crossed so far.
    BandAmplitude transmittance;
    // Cleared only by the visibility miss shader; an opaque surface ends the
    // ray with it still set.
    uint occluded;
};
