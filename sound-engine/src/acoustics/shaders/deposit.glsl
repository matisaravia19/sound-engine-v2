// -----------------------------------------------------------------------------
// Listener-space spatialization and amplitude deposition
// -----------------------------------------------------------------------------

// Atomically adds one ear's complex band amplitudes to the sample nearest the
// arrival time. Contributions outside the configured IR are dropped.
void depositChannel(float sample_position, uint channel, BandAmplitude amplitude) {
    if (!finiteFloat(sample_position)
        || sample_position < -0.5
        || sample_position >= float(pc.sample_count) - 0.5) {
        return;
    }
    uint sample_index = uint(floor(sample_position + 0.5));
    uint real = amplitudeIndex(sample_index, channel, AMPLITUDE_REAL, 0u);
    uint imaginary = amplitudeIndex(sample_index, channel, AMPLITUDE_IMAGINARY, 0u);
    for (uint band = 0u; band < 4u; ++band) {
        if (amplitude.re_low[band] != 0.0) {
            atomicAdd(ir_amplitude.values[real + band], amplitude.re_low[band]);
        }
        if (amplitude.re_high[band] != 0.0) {
            atomicAdd(ir_amplitude.values[real + 4u + band], amplitude.re_high[band]);
        }
        if (amplitude.im_low[band] != 0.0) {
            atomicAdd(ir_amplitude.values[imaginary + band], amplitude.im_low[band]);
        }
        if (amplitude.im_high[band] != 0.0) {
            atomicAdd(ir_amplitude.values[imaginary + 4u + band], amplitude.im_high[band]);
        }
    }
}

// Adds one arrival with the given acoustic path length. Every arrival goes
// through here, whatever its path. Stereo output is spatialized by the
// analytic head model, whose ear factors scale pressure.
void depositArrival(float path_length, vec3 listener_arrival_direction, BandAmplitude amplitude) {
    if (!finiteFloat(path_length)
        || path_length < 0.0
        || path_length > pc.maximum_path_length
        || !finiteAmplitude(amplitude)) {
        return;
    }

    // Air absorbs exp(-m d) of the energy over the whole acoustic length, which
    // every arrival carries, so it is applied once here, as exp(-m d / 2) on
    // pressure.
    amplitude = scaled(
        amplitude,
        exp(-0.5 * pc.air_absorption_low * path_length),
        exp(-0.5 * pc.air_absorption_high * path_length)
    );

    float center_sample_position =
        path_length / max(pc.speed_of_sound, RAY_EPSILON) * float(pc.sample_rate);

    if (pc.output_channels == OUTPUT_CHANNELS_MONO) {
        depositChannel(center_sample_position, 0u, amplitude);
        return;
    }

    // The initial backward path direction points toward the apparent source.
    // Its right-axis projection is positive for arrivals on the listener's right.
    float lateral = clamp(
        dot(normalizeOrZero(listener_arrival_direction), normalizeOrZero(pc.listener_right)),
        -1.0,
        1.0
    );

    // Woodworth's spherical-head delay expressed by the lateral sine. Using
    // asin(lateral) makes front/back and elevation share the expected cone of
    // confusion while preserving the delay sign between the two ears.
    float absolute_lateral = abs(lateral);
    float itd_seconds = pc.head_radius_meters
        / max(pc.speed_of_sound, RAY_EPSILON)
        * (asin(absolute_lateral) + absolute_lateral);
    itd_seconds *= sign(lateral);
    float half_itd_samples = 0.5 * itd_seconds * float(pc.sample_rate);

    // Scalar ILD cannot reproduce frequency-dependent head shadow, but bounding
    // the far ear avoids the hard null that pure amplitude panning produces.
    float far_to_near = pow(10.0, -pc.max_ild_db * absolute_lateral / 20.0);
    float near_factor = inversesqrt(1.0 + far_to_near * far_to_near);
    float far_factor = far_to_near * near_factor;
    float left_factor = lateral < 0.0 ? near_factor : far_factor;
    float right_factor = lateral > 0.0 ? near_factor : far_factor;
    if (lateral == 0.0) {
        left_factor = near_factor;
        right_factor = near_factor;
    }

    depositChannel(center_sample_position + half_itd_samples, 0u, scaled(amplitude, left_factor));
    depositChannel(center_sample_position - half_itd_samples, 1u, scaled(amplitude, right_factor));
}

// Evaluates the direct path listener -> source exactly, with amplitude 1/d in
// every band. Edges do not block it; only geometry does, and the edge sound
// of the diffraction model takes over where it is blocked.
void evaluateDirectPath() {
    vec3 to_source = pc.source_position - pc.listener_position;
    float distance_to_source = length(to_source);
    if (!finiteFloat(distance_to_source) || distance_to_source <= DIRECTION_EPSILON) {
        return;
    }
    vec3 source_direction = to_source / distance_to_source;
    BandAmplitude transmittance;
    if (!traceVisibility(
            pc.listener_position + source_direction * RAY_EPSILON,
            source_direction,
            distance_to_source,
            transmittance
        )) {
        return;
    }
    // Invocation zero evaluates this once; it is not a listener-sphere Monte
    // Carlo sample, so it does not receive the 4*PI/N term.
    depositArrival(distance_to_source, source_direction, scaled(transmittance, 1.0 / distance_to_source));
}
