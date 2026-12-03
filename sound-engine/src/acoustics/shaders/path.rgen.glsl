#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_shader_atomic_float : require
#extension GL_GOOGLE_include_directive : require
#include "transport.glsl"
#include "path_loop.glsl"

// Traces a path and every branch it sets aside, newest first, until none is
// left.
void traceListenerPath(ListenerPath path, float normalization) {
    do {
        while (tracePathStep(path, normalization)) {
        }
    } while (takeWaiting(path));
}

void main() {
    uint ray_index = gl_LaunchIDEXT.x + pc.ray_offset;

    // Direct visibility contributes once, independently of the ray budget.
    if (ray_index == 0u) {
        evaluateDirectPath();
    }

    if (pc.max_bounces == 0u) {
        return;
    }

    // Seeded rotation preserves the existing even spherical launch coverage;
    // continuations retain their independent deterministic random streams.
    uint azimuth_rotation = hashState(pc.sampling_seed);
    vec3 direction = fibonacciSphereDirection(
        ray_index,
        pc.listener_ray_count,
        azimuth_rotation
    );

    ListenerPath path;
    path.origin = pc.listener_position;
    path.vertex = pc.listener_position;
    path.direction = direction;
    path.listener_direction = direction;
    path.amplitude = realAmplitude(vec4(1.0), vec4(1.0));
    path.distance = 0.0;
    path.spreading_start = 0.0;
    path.random_state = hashState(ray_index ^ pc.sampling_seed ^ 0xa511e9b3u);
    path.reflections = 0u;
    path.lit_from = pc.listener_position;
    path.bend_to_edge = 0.0;
    path.bend_passing = 0.0;
    path.bend_wavenumber = 0.0;
    path.bend_side = vec3(0.0);

    // Keep the estimator's spherical measure separate from local path weights.
    float normalization = 4.0 * PI / float(pc.listener_ray_count);
    path.ray_solid_angle = normalization;
    traceListenerPath(path, normalization);
}
