// Frequency bands traced, and the complex pressure amplitude per band carried
// by every path and deposited by every arrival. Phases follow the
// exp(j omega t) convention: a negative phase is a lag.

// Materials are given in eight octave bands (62.5 Hz to 8 kHz). A trace
// carries BAND_COUNT bands, which the host sets when compiling the shaders
// (`TracedBands`): the octaves merged into that many groups of neighbours,
// band b covering octaves [8b / BAND_COUNT, 8(b + 1) / BAND_COUNT). Fewer
// bands make every path lighter; the synthesis on the host uses the same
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
    float re[BAND_COUNT];
    float im[BAND_COUNT];
};

// The same real amplitude in every band.
BandAmplitude uniformAmplitude(float value) {
    BandAmplitude a;
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        a.re[band] = value;
        a.im[band] = 0.0;
    }
    return a;
}

// Scales every band by its own real factor.
BandAmplitude scaled(BandAmplitude a, float factors[BAND_COUNT]) {
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        a.re[band] *= factors[band];
        a.im[band] *= factors[band];
    }
    return a;
}

BandAmplitude scaled(BandAmplitude a, float factor) {
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        a.re[band] *= factor;
        a.im[band] *= factor;
    }
    return a;
}

// Band-by-band complex product.
BandAmplitude multiplied(BandAmplitude a, BandAmplitude b) {
    BandAmplitude product;
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        product.re[band] = a.re[band] * b.re[band] - a.im[band] * b.im[band];
        product.im[band] = a.re[band] * b.im[band] + a.im[band] * b.re[band];
    }
    return product;
}

// Squared magnitude (energy) of one band.
float bandPower(BandAmplitude a, uint band) {
    return a.re[band] * a.re[band] + a.im[band] * a.im[band];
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
        if (isnan(a.re[band]) || isinf(a.re[band]) || isnan(a.im[band]) || isinf(a.im[band])) {
            return false;
        }
    }
    return true;
}
