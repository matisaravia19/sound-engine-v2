// Per-octave coefficients as uploaded; see GpuMaterial for their
// construction. Paths read them merged into the traced bands (loadMaterial).
struct OctaveMaterial {
    // Reflected energy fraction, 1 - absorption.
    float reflection[OCTAVE_COUNT];
    // Fraction of the reflected energy scattered diffusely (Lambert).
    float scattering[OCTAVE_COUNT];
    // Energy fraction passing through, applied on entering the object.
    float transmission[OCTAVE_COUNT];
    // Phase in radians the transmitted pressure gains (exp(j omega t)).
    float transmission_phase[OCTAVE_COUNT];
    // Phase in radians specularly reflected pressure gains.
    float reflection_phase[OCTAVE_COUNT];
};

layout(std430, set = 0, binding = 3) readonly buffer SceneMaterialBuffer {
    OctaveMaterial materials[];
} scene_materials;

// A material in the traced bands, with the same meaning per band.
struct SceneMaterial {
    float reflection[BAND_COUNT];
    float scattering[BAND_COUNT];
    float transmission[BAND_COUNT];
    float transmission_phase[BAND_COUNT];
    float reflection_phase[BAND_COUNT];
};

// Reads a material and merges its octaves into the traced bands: energy
// fractions are averaged over the octaves a band covers, phases averaged on
// the circle (as unit vectors), so that phases near +PI and -PI average to PI
// rather than zero. A band of one octave takes its values unchanged.
SceneMaterial loadMaterial(uint index) {
    OctaveMaterial octaves = scene_materials.materials[index];
    SceneMaterial material;
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        uint first = bandFirstOctave(band);
        uint end = bandFirstOctave(band + 1u);
        if (end - first == 1u) {
            material.reflection[band] = octaves.reflection[first];
            material.scattering[band] = octaves.scattering[first];
            material.transmission[band] = octaves.transmission[first];
            material.transmission_phase[band] = octaves.transmission_phase[first];
            material.reflection_phase[band] = octaves.reflection_phase[first];
            continue;
        }
        float reflection = 0.0;
        float scattering = 0.0;
        float transmission = 0.0;
        vec2 transmission_phase = vec2(0.0);
        vec2 reflection_phase = vec2(0.0);
        for (uint octave = first; octave < end; ++octave) {
            reflection += octaves.reflection[octave];
            scattering += octaves.scattering[octave];
            transmission += octaves.transmission[octave];
            transmission_phase += vec2(cos(octaves.transmission_phase[octave]), sin(octaves.transmission_phase[octave]));
            reflection_phase += vec2(cos(octaves.reflection_phase[octave]), sin(octaves.reflection_phase[octave]));
        }
        float count = float(end - first);
        material.reflection[band] = reflection / count;
        material.scattering[band] = scattering / count;
        material.transmission[band] = transmission / count;
        material.transmission_phase[band] = atan(transmission_phase.y, transmission_phase.x);
        material.reflection_phase[band] = atan(reflection_phase.y, reflection_phase.x);
    }
    return material;
}

bool isTransmissive(SceneMaterial material) {
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        if (material.transmission[band] > 0.0) {
            return true;
        }
    }
    return false;
}

// Pressure factor of passing through: the square root of the transmitted
// energy, at the transmission phase.
BandAmplitude transmissionAmplitude(SceneMaterial material) {
    BandAmplitude a;
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        float magnitude = sqrt(clamp(material.transmission[band], 0.0, 1.0));
        a.re[band] = magnitude * cos(material.transmission_phase[band]);
        a.im[band] = magnitude * sin(material.transmission_phase[band]);
    }
    return a;
}

// Pressure factor of the specular (mirror) part of a reflection: the square
// root of its energy, R (1 - s), at the reflection phase.
BandAmplitude specularAmplitude(SceneMaterial material) {
    BandAmplitude a;
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        float magnitude = sqrt(clamp(material.reflection[band], 0.0, 1.0)
            * (1.0 - clamp(material.scattering[band], 0.0, 1.0)));
        a.re[band] = magnitude * cos(material.reflection_phase[band]);
        a.im[band] = magnitude * sin(material.reflection_phase[band]);
    }
    return a;
}

// Pressure factor of the diffuse part of a reflection, the square root of its
// energy R s, per band. Its phase is random (see surface.glsl).
void diffuseAmplitude(SceneMaterial material, out float factors[BAND_COUNT]) {
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        factors[band] = sqrt(clamp(material.reflection[band], 0.0, 1.0)
            * clamp(material.scattering[band], 0.0, 1.0));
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
