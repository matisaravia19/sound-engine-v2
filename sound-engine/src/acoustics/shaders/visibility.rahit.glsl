#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#include "payloads.glsl"
#include "materials.glsl"
#include "scene_objects.glsl"

// Surface any-hit, run only by visibility rays: continuation rays force
// opacity, so they never reach it and the payload here is always the
// visibility payload. Transmissive surfaces let the connection through,
// multiplying its transmittance and adding their phase on entering the
// object; leaving is free, so a closed object is counted once. Any other surface keeps its hit, and the
// terminate-on-first-hit flag then ends the ray as blocked.

layout(location = 1) rayPayloadInEXT VisibilityPayload payload;

void main() {
    SceneObject object = scene_objects.objects[gl_InstanceCustomIndexEXT];
    SceneMaterial material = scene_materials.materials[object.material_index];
    vec3 p0;
    vec3 p1;
    vec3 p2;
    if (!isTransmissive(material) || !loadObjectTriangle(object, gl_PrimitiveID, p0, p1, p2)) {
        return;
    }
    // Entering versus leaving does not change under the instance transform,
    // so it is decided in object space, where the winding gives the outward
    // normal.
    if (dot(cross(p1 - p0, p2 - p0), gl_ObjectRayDirectionEXT) < 0.0) {
        payload.transmittance_low *= material.transmission_low;
        payload.transmittance_high *= material.transmission_high;
        payload.phase_low += material.transmission_phase_low;
        payload.phase_high += material.transmission_phase_high;
    }
    ignoreIntersectionEXT;
}
