// Frequency bands traced, and the signed pressure amplitude per band carried
// by every path and deposited by every arrival. A negative amplitude is a
// pressure of the opposite sign: the pulse arrives inverted.

// Materials are given in eight octave bands (62.5 Hz to 8 kHz). A trace
// carries BAND_COUNT bands, which the host sets when compiling the shaders
// (`TracedBands`): the octaves merged into that many groups of neighbours,
// band b covering octaves [8b / BAND_COUNT, 8(b + 1) / BAND_COUNT). Fewer
// bands make every path lighter; synthesis (synthesis.rs) uses the same
// grouping. It is a compile-time constant rather than a specialization
// constant because paths are copied whole, which GLSL forbids for structs
// with specialization-sized arrays.
#ifndef TRACED_BAND_COUNT
#error "The host must define TRACED_BAND_COUNT, in [1, 8]"
#endif
const uint OCTAVE_COUNT = 8u;
const float LOWEST_OCTAVE_HZ = 62.5;
const uint BAND_COUNT = TRACED_BAND_COUNT;

// First octave of `band`; the band ends where band + 1 starts.
uint bandFirstOctave(uint band) {
    return band * OCTAVE_COUNT / BAND_COUNT;
}

// Centre of a band: the geometric mean of the octave centres it covers.
float bandCenterHz(uint band) {
    uint first = bandFirstOctave(band);
    uint last = bandFirstOctave(band + 1u) - 1u;
    return LOWEST_OCTAVE_HZ * exp2(0.5 * float(first + last));
}

struct BandAmplitude {
    float value[BAND_COUNT];
};

// The same amplitude in every band.
BandAmplitude uniformAmplitude(float value) {
    BandAmplitude a;
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        a.value[band] = value;
    }
    return a;
}

// Scales every band by its own factor.
BandAmplitude scaled(BandAmplitude a, float factors[BAND_COUNT]) {
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        a.value[band] *= factors[band];
    }
    return a;
}

BandAmplitude scaled(BandAmplitude a, float factor) {
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        a.value[band] *= factor;
    }
    return a;
}

// Band-by-band product.
BandAmplitude multiplied(BandAmplitude a, BandAmplitude b) {
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        a.value[band] *= b.value[band];
    }
    return a;
}

// Energy of one band: its squared amplitude.
float bandPower(BandAmplitude a, uint band) {
    return a.value[band] * a.value[band];
}

// Energy of the strongest band.
float strongestPower(BandAmplitude a) {
    float strongest = 0.0;
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        strongest = max(strongest, bandPower(a, band));
    }
    return strongest;
}

bool finiteAmplitude(BandAmplitude a) {
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        if (isnan(a.value[band]) || isinf(a.value[band])) {
            return false;
        }
    }
    return true;
}
