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
// multiplying its transmittance by their pressure factor on entering the
// object, at the angle the ray enters it; leaving is free, so a closed object
// is counted once. Any other
// surface keeps its hit, and the terminate-on-first-hit flag then ends the ray
// as blocked.

layout(location = 1) rayPayloadInEXT VisibilityPayload payload;

void main() {
    SceneObject object = scene_objects.objects[gl_InstanceCustomIndexEXT];
    SceneMaterial material = loadMaterial(object.material_index);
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
        // The angle needs world space, where non-uniform scaling has been
        // applied: the triangle's world normal, as the closest-hit stage
        // builds it.
        mat4 to_world = object.object_to_world;
        vec3 w0 = (to_world * vec4(p0, 1.0)).xyz;
        vec3 world_normal = cross((to_world * vec4(p1, 1.0)).xyz - w0, (to_world * vec4(p2, 1.0)).xyz - w0);
        float cos_incidence = dot(normalize(world_normal), normalize(gl_WorldRayDirectionEXT));
        // A degenerate triangle has no angle; take normal incidence.
        if (isnan(cos_incidence)) {
            cos_incidence = 1.0;
        }
        payload.transmittance = multiplied(
            payload.transmittance,
            surfaceResponse(material, cos_incidence).transmission
        );
    }
    ignoreIntersectionEXT;
}
