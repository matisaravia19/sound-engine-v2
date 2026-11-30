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

// Pressure factor of passing through: the square root of the transmitted
// energy, at the transmission phase.
BandAmplitude transmissionAmplitude(SceneMaterial material) {
    return polarAmplitude(
        sqrt(clamp(material.transmission_low, 0.0, 1.0)),
        sqrt(clamp(material.transmission_high, 0.0, 1.0)),
        material.transmission_phase_low,
        material.transmission_phase_high
    );
}

// Pressure factor of the specular (mirror) part of a reflection: the square
// root of its energy, R (1 - s), at the reflection phase.
BandAmplitude specularAmplitude(SceneMaterial material) {
    vec4 reflection_low = clamp(material.reflection_low, 0.0, 1.0);
    vec4 reflection_high = clamp(material.reflection_high, 0.0, 1.0);
    return polarAmplitude(
        sqrt(reflection_low * (1.0 - clamp(material.scattering_low, 0.0, 1.0))),
        sqrt(reflection_high * (1.0 - clamp(material.scattering_high, 0.0, 1.0))),
        material.reflection_phase_low,
        material.reflection_phase_high
    );
}

// Pressure factor of the diffuse part of a reflection, the square root of its
// energy R s, bands 0-3 and 4-7. Its phase is random (see surface.glsl).
vec4 diffuseAmplitudeLow(SceneMaterial material) {
    return sqrt(clamp(material.reflection_low, 0.0, 1.0) * clamp(material.scattering_low, 0.0, 1.0));
}

vec4 diffuseAmplitudeHigh(SceneMaterial material) {
    return sqrt(clamp(material.reflection_high, 0.0, 1.0) * clamp(material.scattering_high, 0.0, 1.0));
}
