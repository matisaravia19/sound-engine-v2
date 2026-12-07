// Per-octave material as uploaded (GpuMaterial): the scattering coefficient
// and two signed pressure factors, the same at every angle of incidence. The
// reflection factor R has R^2 = 1 - absorption, the transmission factor T has
// T^2 = transmission; a negative factor inverts the pressure.
struct OctaveMaterial {
    // Fraction of the reflected energy scattered diffusely (Lambert).
    float scattering[OCTAVE_COUNT];
    float reflection[OCTAVE_COUNT];
    float transmission[OCTAVE_COUNT];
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

// A band's factor from the summed energy and summed signs of its `count`
// octaves: the root of their mean energy, so the energy is kept, with the
// sign most of them have, positive on a tie. A band of one octave takes its
// octave's factor.
float mergedOctaves(float energy, float signs, float count) {
    float magnitude = sqrt(energy / count);
    return signs < 0.0 ? -magnitude : magnitude;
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
        float reflection_signs = 0.0;
        float transmission_signs = 0.0;
        for (uint octave = first; octave < end; ++octave) {
            float reflection = octaves.reflection[octave];
            float transmission = octaves.transmission[octave];
            scattering += octaves.scattering[octave];
            reflected += reflection * reflection;
            transmitted += transmission * transmission;
            reflection_signs += sign(reflection);
            transmission_signs += sign(transmission);
        }
        float count = float(end - first);
        material.reflection.value[band] = mergedOctaves(reflected, reflection_signs, count);
        material.transmission.value[band] = mergedOctaves(transmitted, transmission_signs, count);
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
// sqrt(1 - s) R, the mirror share of its energy with its sign.
BandAmplitude specularAmplitude(SceneMaterial material) {
    float mirror[BAND_COUNT];
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        mirror[band] = sqrt(1.0 - material.scattering[band]);
    }
    return scaled(material.reflection, mirror);
}

// Pressure factor of the diffuse part of a reflection, per band:
// sqrt(s) |R|, the root of the diffuse share of the reflected energy. Its
// sign is random (see surface.glsl).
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
