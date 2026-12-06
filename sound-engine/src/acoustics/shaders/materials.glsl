// Per-octave material as uploaded (GpuMaterial): the scattering coefficient
// and two normalized admittances, Y = rho c / Z. The even admittance answers
// the same pressure on both faces, the odd one opposite pressures (see
// `Material`). Equal admittances make an opaque surface, zero a rigid one.
struct OctaveMaterial {
    // Fraction of the reflected energy scattered diffusely (Lambert).
    float scattering[OCTAVE_COUNT];
    float even_re[OCTAVE_COUNT];
    float even_im[OCTAVE_COUNT];
    float odd_re[OCTAVE_COUNT];
    float odd_im[OCTAVE_COUNT];
};

layout(std430, set = 0, binding = 3) readonly buffer SceneMaterialBuffer {
    OctaveMaterial materials[];
} scene_materials;

// A material as paths read it: the octaves' admittances, which every hit
// evaluates at its own angle (surfaceResponse), and the scattering already
// averaged into the traced bands.
struct SceneMaterial {
    OctaveMaterial octaves;
    float scattering[BAND_COUNT];
    // The admittances differ in some octave: sound passes through.
    bool transmissive;
};

SceneMaterial loadMaterial(uint index) {
    SceneMaterial material;
    material.octaves = scene_materials.materials[index];
    material.transmissive = false;
    for (uint octave = 0u; octave < OCTAVE_COUNT; ++octave) {
        if (material.octaves.even_re[octave] != material.octaves.odd_re[octave]
            || material.octaves.even_im[octave] != material.octaves.odd_im[octave]) {
            material.transmissive = true;
        }
    }
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        uint first = bandFirstOctave(band);
        uint end = bandFirstOctave(band + 1u);
        float scattering = 0.0;
        for (uint octave = first; octave < end; ++octave) {
            scattering += material.octaves.scattering[octave];
        }
        material.scattering[band] = clamp(scattering / float(end - first), 0.0, 1.0);
    }
    return material;
}

bool isTransmissive(SceneMaterial material) {
    return material.transmissive;
}

// Pressure factors of a surface for a plane wave meeting it at one angle:
// what it reflects (mirror and diffuse parts together) and what it lets
// through, per traced band.
struct SurfaceResponse {
    BandAmplitude reflection;
    BandAmplitude transmission;
};

// Incidence cosines are floored here, so that a rigid surface still reflects
// fully at grazing incidence instead of dividing zero by zero.
const float MIN_INCIDENCE_COSINE = 1.0e-6;

vec2 complexDivide(vec2 a, vec2 b) {
    return vec2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y) / dot(b, b);
}

// Reflection factor of one mode, (c - Y) / (c + Y). A non-negative real part
// of Y keeps |c + Y| >= c, so the floored cosine keeps it finite.
vec2 modeReflection(float re, float im, float c) {
    return complexDivide(vec2(c - re, -im), vec2(c + re, im));
}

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

// Reflection and transmission at an incidence angle of cosine
// `cos_incidence`, per octave and then merged into the traced bands. Each
// mode reflects r = (c - Y) / (c + Y); the surface reflects
// R = (r_even + r_odd) / 2 and lets through T = (r_even - r_odd) / 2.
SurfaceResponse surfaceResponse(SceneMaterial material, float cos_incidence) {
    float c = max(abs(cos_incidence), MIN_INCIDENCE_COSINE);
    SurfaceResponse response;
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        uint first = bandFirstOctave(band);
        uint end = bandFirstOctave(band + 1u);
        float reflected = 0.0;
        float transmitted = 0.0;
        vec2 reflection_direction = vec2(0.0);
        vec2 transmission_direction = vec2(0.0);
        for (uint octave = first; octave < end; ++octave) {
            vec2 even = modeReflection(material.octaves.even_re[octave], material.octaves.even_im[octave], c);
            vec2 odd = modeReflection(material.octaves.odd_re[octave], material.octaves.odd_im[octave], c);
            accumulateOctave(0.5 * (even + odd), reflected, reflection_direction);
            accumulateOctave(0.5 * (even - odd), transmitted, transmission_direction);
        }
        float count = float(end - first);
        vec2 reflection = mergedOctaves(reflected, reflection_direction, count);
        vec2 transmission = mergedOctaves(transmitted, transmission_direction, count);
        response.reflection.re[band] = reflection.x;
        response.reflection.im[band] = reflection.y;
        response.transmission.re[band] = transmission.x;
        response.transmission.im[band] = transmission.y;
    }
    return response;
}

// Pressure factor of the specular (mirror) part of a reflection whose full
// factor is `reflection`: sqrt(1 - s) R, the mirror share of its energy at
// its phase.
BandAmplitude specularAmplitude(SceneMaterial material, BandAmplitude reflection) {
    float mirror[BAND_COUNT];
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        mirror[band] = sqrt(1.0 - material.scattering[band]);
    }
    return scaled(reflection, mirror);
}

// Pressure factor of the diffuse part of a reflection, per band, from the
// reflection factors at the angles it arrives and leaves at:
// sqrt(s |R_in| |R_out|). Using both angles alike keeps the factor the same
// whichever way the path is traced; its phase is random (see surface.glsl).
void diffuseAmplitude(
    SceneMaterial material,
    BandAmplitude reflection_in,
    BandAmplitude reflection_out,
    out float factors[BAND_COUNT]
) {
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        // |R_in| |R_out|, from the two energies.
        float magnitudes = sqrt(bandPower(reflection_in, band) * bandPower(reflection_out, band));
        factors[band] = sqrt(material.scattering[band] * magnitudes);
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
