// Complex pressure amplitude per octave band, carried by every path and
// deposited by every arrival. Phases follow the exp(j omega t) convention: a
// negative phase is a lag.

struct BandAmplitude {
    // Real and imaginary parts of bands 0-3 and 4-7.
    vec4 re_low;
    vec4 re_high;
    vec4 im_low;
    vec4 im_high;
};

// Real amplitudes per band.
BandAmplitude realAmplitude(vec4 low, vec4 high) {
    return BandAmplitude(low, high, vec4(0.0), vec4(0.0));
}

// Amplitudes of the given magnitude and phase per band.
BandAmplitude polarAmplitude(vec4 magnitude_low, vec4 magnitude_high, vec4 phase_low, vec4 phase_high) {
    return BandAmplitude(
        magnitude_low * cos(phase_low),
        magnitude_high * cos(phase_high),
        magnitude_low * sin(phase_low),
        magnitude_high * sin(phase_high)
    );
}

// Scales every band by its own real factor.
BandAmplitude scaled(BandAmplitude a, vec4 low, vec4 high) {
    return BandAmplitude(a.re_low * low, a.re_high * high, a.im_low * low, a.im_high * high);
}

BandAmplitude scaled(BandAmplitude a, float factor) {
    return BandAmplitude(a.re_low * factor, a.re_high * factor, a.im_low * factor, a.im_high * factor);
}

// Band-by-band complex product.
BandAmplitude multiplied(BandAmplitude a, BandAmplitude b) {
    return BandAmplitude(
        a.re_low * b.re_low - a.im_low * b.im_low,
        a.re_high * b.re_high - a.im_high * b.im_high,
        a.re_low * b.im_low + a.im_low * b.re_low,
        a.re_high * b.im_high + a.im_high * b.re_high
    );
}

// Squared magnitude (energy) of bands 0-3 and 4-7.
vec4 powerLow(BandAmplitude a) {
    return a.re_low * a.re_low + a.im_low * a.im_low;
}

vec4 powerHigh(BandAmplitude a) {
    return a.re_high * a.re_high + a.im_high * a.im_high;
}

bool finiteAmplitude(BandAmplitude a) {
    return !any(isnan(a.re_low)) && !any(isinf(a.re_low))
        && !any(isnan(a.re_high)) && !any(isinf(a.re_high))
        && !any(isnan(a.im_low)) && !any(isinf(a.im_low))
        && !any(isnan(a.im_high)) && !any(isinf(a.im_high));
}
