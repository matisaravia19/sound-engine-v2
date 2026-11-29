#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#include "payloads.glsl"
#include "scene_objects.glsl"

// Surface closest-hit is intentionally a traversal adapter. It reconstructs
// the world-space geometric normal and material index needed by ray generation,
// but performs no acoustic response evaluation and launches no child rays.

layout(location = 0) rayPayloadInEXT HitPayload payload;

vec3 transformPoint(mat4 object_to_world, vec3 point) {
    return (object_to_world * vec4(point, 1.0)).xyz;
}

void main() {
    // Scene instance custom indices address the compact active-object table
    // uploaded alongside the TLAS.
    SceneObject object = scene_objects.objects[gl_InstanceCustomIndexEXT];
    vec3 p0;
    vec3 p1;
    vec3 p2;
    if (!loadObjectTriangle(object, gl_PrimitiveID, p0, p1, p2)) {
        payload.hit_type = HIT_NONE;
        return;
    }
    p0 = transformPoint(object.object_to_world, p0);
    p1 = transformPoint(object.object_to_world, p1);
    p2 = transformPoint(object.object_to_world, p2);
    // Recompute a geometric normal after object-to-world transformation so
    // non-uniform object transforms do not require a separate normal matrix.
    // A mirroring transform reverses the winding; the determinant sign undoes
    // that, so the normal keeps pointing out of a closed mesh. It is not
    // oriented against the ray: ray generation needs the side that was hit.
    float handedness = determinant(mat3(object.object_to_world)) < 0.0 ? -1.0 : 1.0;
    vec3 normal = handedness * normalize(cross(p1 - p0, p2 - p0));
    if (any(isnan(normal)) || any(isinf(normal)) || dot(normal, normal) <= 0.0) {
        normal = -normalize(gl_WorldRayDirectionEXT);
    }

    payload.hit_type = HIT_SURFACE;
    payload.t = gl_HitTEXT;
    payload.edge_coordinates = vec2(0.0);
    payload.world_normal = normal;
    payload.data_id = object.material_index;
}
