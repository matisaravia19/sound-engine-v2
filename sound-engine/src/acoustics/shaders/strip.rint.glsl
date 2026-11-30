#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_GOOGLE_include_directive : require
#include "edge_records.glsl"

const float DIFFRACTION_PLANE_EPSILON = 0.00001;
const float FLAT_WEDGE_RADIANS = 3.14160265;

// Passed to closest-hit. x is the hit's distance to the closest edge point; y
// is that point's distance along the finite edge, the edge source it picks.
hitAttributeEXT vec2 diffraction_hit;

void main() {
    DiffractionEdge edge = diffraction_edges.edges[gl_PrimitiveID];

    // A wedge of PI or less is a plane continuation with no shadow, so it
    // cannot diffract; its strip is invisible to every trace.
    if (edge.edge_angle_radians <= FLAT_WEDGE_RADIANS) {
        return;
    }

    // The diffraction primitive is a finite plane strip beside the authored
    // edge, which paths cross to find edge points. The procedural instance is
    // identity-transformed because edge records are already stored in world
    // coordinates.
    float denom = dot(gl_ObjectRayDirectionEXT, edge.positive_plane_normal);
    if (abs(denom) <= DIFFRACTION_PLANE_EPSILON) {
        return;
    }

    // Intersect the infinite plane first. reportIntersectionEXT below turns it
    // into a finite AABB-contained primitive only after the strip tests pass.
    float hit_t = dot(edge.start - gl_ObjectRayOriginEXT, edge.positive_plane_normal) / denom;
    if (hit_t < gl_RayTminEXT || hit_t > gl_RayTmaxEXT) {
        return;
    }

    vec3 hit_position = gl_ObjectRayOriginEXT + gl_ObjectRayDirectionEXT * hit_t;
    // edge_dir is unit length, so edge_t is both the projection parameter and a
    // physical distance in meters from the authored start point.
    float edge_t = dot(hit_position - edge.start, edge.edge_dir);

    // Clamp the virtual strip to the actual edge segment so an authored edge does
    // not diffract rays past its endpoints.
    if (edge_t < 0.0 || edge_t > edge.edge_length) {
        return;
    }

    vec3 closest = edge.start + edge.edge_dir * edge_t;
    // The negative half-strip lies inside the solid wedge (or in the thin
    // screen). It is not part of the exterior sampling support.
    if (dot(hit_position - closest, edge.bisector_dir) < 0.0) {
        return;
    }
    float distance_to_edge = length(hit_position - closest);

    // Crossings farther than the strip width do not sample the edge.
    if (distance_to_edge >= edge.diffraction_radius) {
        return;
    }

    // x is the distance to the edge; y picks the edge point.
    diffraction_hit = vec2(distance_to_edge, edge_t);
    reportIntersectionEXT(hit_t, 0);
}
