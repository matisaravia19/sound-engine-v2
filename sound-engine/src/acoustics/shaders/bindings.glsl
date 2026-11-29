#include "payloads.glsl"
#include "edge_records.glsl"

const float PI = 3.14159265358979323846;
const float TWO_PI = 6.28318530717958647692;
// Origins are moved off accepted geometry to avoid immediately re-hitting the
// same primitive. This is a geometric tolerance, not an acoustic distance.
const float RAY_EPSILON = 0.001;
const float DIRECTION_EPSILON = 0.00001;
// Gaussian Fresnel windows are cut beyond exp(-40) of their peak. The dropped
// tail is negligible, and contributions never reach float underflow, where
// scaling the source would change which ones round to zero.
const float WINDOW_TAIL_EXPONENT = 40.0;
const uint OUTPUT_CHANNELS_MONO = 0;
const uint OUTPUT_CHANNELS_STEREO = 1;
const uint OUTPUT_CHANNELS_BINAURAL = 2;
// Surfaces and virtual diffraction strips use disjoint instance masks. Both
// continuation and source connections see both: a connection crossing a strip
// is blocked, because the paths deflected by that strip carry its energy.
const uint SURFACE_GEOMETRY_MASK = 0x01;
const uint DIFFRACTION_STRIP_MASK = 0x02;
const uint CONTINUATION_GEOMETRY_MASK = 0x03;

// -----------------------------------------------------------------------------
// Scene inputs and traversal payloads
// -----------------------------------------------------------------------------

layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;

// Octave bands carried by every path. Must match BAND_CENTER_HZ in
// synthesis.rs, which turns the band energies into a pressure IR.
const uint BAND_COUNT = 8;
const float BAND_CENTER_HZ[8] = float[8](62.5, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0);

// Arrivals without a diffuse reflection, whose delay is exact up to the
// Fresnel zone, are synthesized as positive impulses; diffuse arrivals as
// random-sign noise. They are kept apart.
const uint ENERGY_COHERENT = 0;
const uint ENERGY_DIFFUSE = 1;

// Band energy histogram at sample resolution, two channels and two kinds per
// sample. Float storage-buffer atomics are a required device feature, so
// paths deposit without an intermediate contribution list.
layout(std430, set = 0, binding = 1) buffer EnergyBuffer {
    float values[];
} ir_energy;

uint energyIndex(uint sample_index, uint channel, uint kind, uint band) {
    return ((sample_index * 2u + channel) * 2u + kind) * BAND_COUNT + band;
}

// Per-band energy coefficients, bands 0-3 then 4-7; see GpuMaterial for
// their construction.
struct SceneMaterial {
    // Reflected energy fraction, 1 - absorption.
    vec4 reflection_low;
    vec4 reflection_high;
    // Fraction of the reflected energy scattered diffusely (Lambert).
    vec4 scattering_low;
    vec4 scattering_high;
};

layout(std430, set = 0, binding = 3) readonly buffer SceneMaterialBuffer {
    SceneMaterial materials[];
} scene_materials;

// Separate payload locations prevent the compact visibility query from
// clobbering the continuation result between sequential traceRayEXT calls
// in the same ray-generation invocation.
layout(location = 0) rayPayloadEXT HitPayload hit_payload;
layout(location = 1) rayPayloadEXT VisibilityPayload visibility_payload;

// Explicit offsets mirror ListenerTracePushConstants on the host. vec3 values
// occupy twelve bytes here, so relying on implicit layout would be error-prone.
layout(push_constant) uniform PushConstants {
    layout(offset = 0) vec3 source_position;
    layout(offset = 12) float source_amplitude;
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
    // Energy absorption of air per meter, bands 0-3 and 4-7.
    layout(offset = 96) vec4 air_absorption_low;
    layout(offset = 112) vec4 air_absorption_high;
} pc;
