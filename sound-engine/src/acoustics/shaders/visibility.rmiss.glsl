#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_GOOGLE_include_directive : require
#include "payloads.glsl"

// Reaching this miss shader proves that no surface or diffraction strip was found
// before the source distance supplied as the ray's tmax. It is the only stage
// that writes the visibility payload: ray generation starts it as occluded and
// hits skip closest-hit shaders.

layout(location = 1) rayPayloadInEXT VisibilityPayload payload;

void main() {
    payload.occluded = 0u;
}
