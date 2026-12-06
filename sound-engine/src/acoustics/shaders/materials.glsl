// Per-octave material as uploaded (GpuMaterial): the scattering coefficient
// and two complex pressure factors, the same at every angle of incidence.
// The reflection factor R has |R|^2 = 1 - absorption and the reflection's
// phase; the transmission factor T has |T|^2 = transmission and its phase.
struct OctaveMaterial {
    // Fraction of the reflected energy scattered diffusely (Lambert).
    float scattering[OCTAVE_COUNT];
    float reflection_re[OCTAVE_COUNT];
    float reflection_im[OCTAVE_COUNT];
    float transmission_re[OCTAVE_COUNT];
    float transmission_im[OCTAVE_COUNT];
};

layout(std430, set = 0, binding = 3) readonly buffer SceneMaterialBuffer {
    OctaveMaterial materials[];
} scene_materials;

// A material in the traced bands: the same quantities, octaves merged.
struct SceneMaterial {
    // Pressure factor of the whole reflection, mirror and diffuse parts.
    BandAmplitude reflection;
    // Pressure factor of passing through, applied on entering the object.
    BandAmplitude transmission;
    float scattering[BAND_COUNT];
    // Some octave lets sound through.
    bool transmissive;
};

// Adds one octave's factor to a band: its energy, and its unit phasor.
void accumulateOctave(vec2 value, inout float energy, inout vec2 direction) {
    float power = dot(value, value);
    energy += power;
    if (power > 0.0) {
        direction += value * inversesqrt(power);
    }
}

// A band's factor from its octaves: the root of their mean energy at the
// direction of their summed unit phasors, so phases near +PI and -PI average
// to PI rather than zero and energy is kept when phases differ. A band of
// one octave takes its octave's factor.
vec2 mergedOctaves(float energy, vec2 direction, float count) {
    float magnitude = sqrt(energy / count);
    float length_direction = length(direction);
    return length_direction > 0.0 ? direction * (magnitude / length_direction) : vec2(magnitude, 0.0);
}

SceneMaterial loadMaterial(uint index) {
    OctaveMaterial octaves = scene_materials.materials[index];
    SceneMaterial material;
    material.transmissive = false;
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        uint first = bandFirstOctave(band);
        uint end = bandFirstOctave(band + 1u);
        float scattering = 0.0;
        float reflected = 0.0;
        float transmitted = 0.0;
        vec2 reflection_direction = vec2(0.0);
        vec2 transmission_direction = vec2(0.0);
        for (uint octave = first; octave < end; ++octave) {
            scattering += octaves.scattering[octave];
            accumulateOctave(
                vec2(octaves.reflection_re[octave], octaves.reflection_im[octave]),
                reflected,
                reflection_direction
            );
            accumulateOctave(
                vec2(octaves.transmission_re[octave], octaves.transmission_im[octave]),
                transmitted,
                transmission_direction
            );
        }
        float count = float(end - first);
        vec2 reflection = mergedOctaves(reflected, reflection_direction, count);
        vec2 transmission = mergedOctaves(transmitted, transmission_direction, count);
        material.reflection.re[band] = reflection.x;
        material.reflection.im[band] = reflection.y;
        material.transmission.re[band] = transmission.x;
        material.transmission.im[band] = transmission.y;
        material.scattering[band] = clamp(scattering / count, 0.0, 1.0);
        if (transmitted > 0.0) {
            material.transmissive = true;
        }
    }
    return material;
}

bool isTransmissive(SceneMaterial material) {
    return material.transmissive;
}

// Pressure factor of the specular (mirror) part of a reflection:
// sqrt(1 - s) R, the mirror share of its energy at its phase.
BandAmplitude specularAmplitude(SceneMaterial material) {
    float mirror[BAND_COUNT];
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        mirror[band] = sqrt(1.0 - material.scattering[band]);
    }
    return scaled(material.reflection, mirror);
}

// Pressure factor of the diffuse part of a reflection, per band:
// sqrt(s) |R|, the root of the diffuse share of the reflected energy. Its
// phase is random (see surface.glsl).
void diffuseAmplitude(SceneMaterial material, out float factors[BAND_COUNT]) {
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        factors[band] = sqrt(material.scattering[band] * bandPower(material.reflection, band));
    }
}

bool anyPositive(float values[BAND_COUNT]) {
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        if (values[band] > 0.0) {
            return true;
        }
    }
    return false;
}
