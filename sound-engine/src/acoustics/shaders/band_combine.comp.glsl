#version 450

// Blends the transformed band rows into one stereo spectrum (synthesis.rs).
//
// After the forward FFT, row (ear, band) holds the DFT A of its complex band
// signal re + j im. A band value c = |c| e^(j phi) is meant to scale every
// tone of the arrival by |c| and advance it by phi; on positive frequencies
// that is exactly A, on negative ones its mirror. Each band is then weighted
// by complementary real filters that sum to one at every frequency, so equal
// bands give back the plain arrival.
//
// Both ears are packed as left + j right: after the inverse FFT the real part
// is the left ear and the imaginary part the right, which is IrSample.

#ifndef TRACED_BAND_COUNT
#error "The host must define TRACED_BAND_COUNT, in [1, 8]"
#endif
const uint BAND_COUNT = TRACED_BAND_COUNT;
const uint OCTAVE_COUNT = 8u;
const float PI = 3.14159265358979323846;

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

// One row per ear and band, row_length complex values each (BandRows).
layout(std430, set = 0, binding = 0) readonly buffer BandSpectra {
    vec2 values[];
} band_spectra;

// Packed stereo spectrum, row_length complex values.
layout(std430, set = 0, binding = 1) writeonly buffer StereoSpectrum {
    vec2 values[];
} stereo;

layout(push_constant) uniform Constants {
    layout(offset = 0) uint row_length;
    // tan(pi f / sample_rate) of the crossover below each band; slot 0 and
    // slots past BAND_COUNT are unused. Infinite for a crossover at or above
    // Nyquist, which then passes everything.
    layout(offset = 4) float crossover_tan[OCTAVE_COUNT];
} pc;

// Zero-phase lowpass at crossover `index`: a second-order Butterworth biquad
// run forward and backward, whose response is real. With the bilinear
// transform its squared magnitude is 1 / (1 + (tan(w/2) / tan(wc/2))^4).
float lowpass(float tan_half_omega, uint index) {
    float ratio = tan_half_omega / pc.crossover_tan[index];
    ratio *= ratio;
    return 1.0 / (1.0 + ratio * ratio);
}

// Weight of `band`: the lowpass above it minus the lowpass below it. The sum
// over bands telescopes to exactly one.
float bandWeight(uint band, float tan_half_omega) {
    float upper = band + 1u < BAND_COUNT ? lowpass(tan_half_omega, band + 1u) : 1.0;
    float lower = band > 0u ? lowpass(tan_half_omega, band) : 0.0;
    return upper - lower;
}

// One ear's blended spectrum at tone `tone`, for 0 <= tone <= row_length / 2.
vec2 earSpectrum(uint channel, uint tone, float tan_half_omega) {
    vec2 sum = vec2(0.0);
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        uint row = channel * BAND_COUNT + band;
        sum += bandWeight(band, tan_half_omega) * band_spectra.values[row * pc.row_length + tone];
    }
    // Tone zero and the Nyquist tone are their own mirrors, so a real signal
    // has no imaginary part there; that of a phase-shifted band is dropped.
    if (tone == 0u || tone == pc.row_length / 2u) {
        sum.y = 0.0;
    }
    return sum;
}

void main() {
    uint tone = gl_GlobalInvocationID.x;
    uint half_length = pc.row_length / 2u;
    if (tone > half_length) {
        return;
    }
    // At the Nyquist tone tan is huge, every lowpass is zero and the top band
    // takes it all, as it should.
    float tan_half_omega = tan(PI * float(tone) / float(pc.row_length));
    vec2 left = earSpectrum(0u, tone, tan_half_omega);
    vec2 right = earSpectrum(1u, tone, tan_half_omega);
    // left + j right at this tone; at the mirror tone both ears take their
    // conjugates, which keeps each ear real after the inverse transform.
    stereo.values[tone] = vec2(left.x - right.y, left.y + right.x);
    if (tone != 0u && tone != half_length) {
        stereo.values[pc.row_length - tone] = vec2(left.x + right.y, right.x - left.y);
    }
}
