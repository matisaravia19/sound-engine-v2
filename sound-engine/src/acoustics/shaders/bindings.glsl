#include "payloads.glsl"
#include "edge_records.glsl"
#include "materials.glsl"

const float PI = 3.14159265358979323846;
const float TWO_PI = 6.28318530717958647692;
// Origins are moved off accepted geometry to avoid immediately re-hitting the
// same primitive. This is a geometric tolerance, not an acoustic distance.
const float RAY_EPSILON = 0.001;
const float DIRECTION_EPSILON = 0.00001;
// Gaussian Fresnel windows are cut beyond exp(-40) of their peak. The dropped
// tail is negligible, and contributions never reach float underflow, where
// rounding rather than geometry would decide which ones vanish.
const float WINDOW_TAIL_EXPONENT = 40.0;
// A point lies within a mirror reflection's Fresnel zone while its specular
// lobe's exponent there is at most this: the lobe exp(-PI theta^2 / a) over a
// cone of solid angle a reaches one e-fold at the cone's own radius.
const float FRESNEL_ZONE_EXPONENT = 1.0;
const uint OUTPUT_CHANNELS_MONO = 0;
const uint OUTPUT_CHANNELS_STEREO = 1;
// Surfaces and virtual diffraction strips use disjoint instance masks.
// Continuation rays see both, since strips are how paths find edges.
// Connections see only surfaces: a strip is not an obstacle.
const uint SURFACE_GEOMETRY_MASK = 0x01;
const uint DIFFRACTION_STRIP_MASK = 0x02;
const uint CONTINUATION_GEOMETRY_MASK = 0x03;

// -----------------------------------------------------------------------------
// Scene inputs and traversal payloads
// -----------------------------------------------------------------------------

layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;

// Pressure per traced band (amplitude.glsl) at sample resolution: one
// complex row per band, pc.row_length values long, holding the left ear in
// the real part and the right ear (unused in mono) in the imaginary part.
// synthesis.rs transforms the rows in place into a pressure IR (BandRows in
// bands.rs). Every arrival adds into it the same way, whatever its path.
// Float storage-buffer atomics are a required device feature, so paths
// deposit without an intermediate contribution list.
layout(std430, set = 0, binding = 1) buffer AmplitudeBuffer {
    float values[];
} ir_amplitude;

// Separate payload locations prevent the compact visibility query from
// clobbering the continuation result between sequential traceRayEXT calls
// in the same ray-generation invocation.
layout(location = 0) rayPayloadEXT HitPayload hit_payload;
layout(location = 1) rayPayloadEXT VisibilityPayload visibility_payload;

// Explicit offsets mirror ListenerTracePushConstants on the host. vec3 values
// occupy twelve bytes here, so relying on implicit layout would be error-prone.
layout(push_constant) uniform PushConstants {
    layout(offset = 0) vec3 source_position;
    layout(offset = 16) vec3 listener_position;
    layout(offset = 28) float speed_of_sound;
    layout(offset = 32) vec3 listener_right;
    layout(offset = 44) float maximum_path_length;
    layout(offset = 48) uint listener_ray_count;
    layout(offset = 52) uint max_bounces;
    layout(offset = 56) uint sample_rate;
    layout(offset = 60) uint sample_count;
    layout(offset = 64) uint output_channels;
    layout(offset = 68) uint sampling_seed;
    layout(offset = 72) float minimum_throughput;
    layout(offset = 76) float head_radius_meters;
    layout(offset = 80) float max_ild_db;
    // Index of the first listener ray in this dispatch: a trace is split
    // into slices so other GPU work can run between them.
    layout(offset = 84) uint ray_offset;
    // Complex values per band row; samples past sample_count stay zero.
    layout(offset = 88) uint row_length;
    // Energy absorption of air per meter for each traced band, at its
    // centre; slots past BAND_COUNT are unused. Pressure decays at half this
    // rate.
    layout(offset = 96) float air_absorption[OCTAVE_COUNT];
} pc;

// Index of one float in ir_amplitude, matching BandRows::index on the host.
uint amplitudeIndex(uint sample_index, uint channel, uint band) {
    return (band * pc.row_length + sample_index) * 2u + channel;
}
