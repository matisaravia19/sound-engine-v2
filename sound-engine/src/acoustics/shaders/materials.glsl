// Per-band coefficients, bands 0-3 then 4-7; see GpuMaterial for their
// construction.
struct SceneMaterial {
    // Reflected energy fraction, 1 - absorption.
    vec4 reflection_low;
    vec4 reflection_high;
    // Fraction of the reflected energy scattered diffusely (Lambert).
    vec4 scattering_low;
    vec4 scattering_high;
    // Energy fraction passing through, applied on entering the object.
    vec4 transmission_low;
    vec4 transmission_high;
    // Phase in radians the transmitted pressure gains (exp(j omega t)).
    vec4 transmission_phase_low;
    vec4 transmission_phase_high;
    // Phase in radians specularly reflected pressure gains.
    vec4 reflection_phase_low;
    vec4 reflection_phase_high;
};

layout(std430, set = 0, binding = 3) readonly buffer SceneMaterialBuffer {
    SceneMaterial materials[];
} scene_materials;

bool isTransmissive(SceneMaterial material) {
    return any(greaterThan(max(material.transmission_low, material.transmission_high), vec4(0.0)));
}
