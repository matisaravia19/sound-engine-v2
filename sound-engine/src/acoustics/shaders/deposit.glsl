// -----------------------------------------------------------------------------
// Listener-space spatialization and energy deposition
// -----------------------------------------------------------------------------

// Atomically adds one ear's band energies to the sample nearest the arrival
// time. Contributions outside the configured IR are dropped.
void depositChannel(float sample_position, uint channel, uint kind, vec4 low, vec4 high) {
    if (!finiteFloat(sample_position)
        || sample_position < -0.5
        || sample_position >= float(pc.sample_count) - 0.5) {
        return;
    }
    uint base = energyIndex(uint(floor(sample_position + 0.5)), channel, kind, 0u);
    for (uint band = 0u; band < 4u; ++band) {
        if (low[band] > 0.0) {
            atomicAdd(ir_energy.values[base + band], low[band]);
        }
        if (high[band] > 0.0) {
            atomicAdd(ir_energy.values[base + 4u + band], high[band]);
        }
    }
}

// Deposits one arrival's band energies (bands 0-3 in `low`, 4-7 in `high`)
// after the output mode's listener-space spatialization. Panning gains are
// squared because they act on pressure.
void depositEnergy(
    float path_length,
    vec3 listener_arrival_direction,
    uint kind,
    vec4 low,
    vec4 high
) {
    if (!finiteFloat(path_length)
        || path_length < 0.0
        || path_length > pc.maximum_path_length
        || any(isnan(low)) || any(isinf(low))
        || any(isnan(high)) || any(isinf(high))) {
        return;
    }

    float center_sample_position =
        path_length / max(pc.speed_of_sound, RAY_EPSILON) * float(pc.sample_rate);

    if (pc.output_channels == OUTPUT_CHANNELS_MONO) {
        depositChannel(center_sample_position, 0u, kind, low, high);
        return;
    }

    // The initial backward path direction points toward the apparent source.
    // Its right-axis projection is positive for arrivals on the listener's right.
    float lateral = clamp(
        dot(normalizeOrZero(listener_arrival_direction), normalizeOrZero(pc.listener_right)),
        -1.0,
        1.0
    );
    if (pc.output_channels == OUTPUT_CHANNELS_STEREO) {
        // Equal-power stereo panning.
        float left_gain = 0.5 * (1.0 - lateral);
        float right_gain = 0.5 * (1.0 + lateral);
        depositChannel(center_sample_position, 0u, kind, low * left_gain, high * left_gain);
        depositChannel(center_sample_position, 1u, kind, low * right_gain, high * right_gain);
        return;
    }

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
    // the far ear avoids the hard null produced by extreme stereo panning.
    float far_to_near = pow(10.0, -pc.max_ild_db * absolute_lateral / 20.0);
    float near_factor = inversesqrt(1.0 + far_to_near * far_to_near);
    float far_factor = far_to_near * near_factor;
    float left_factor = lateral < 0.0 ? near_factor : far_factor;
    float right_factor = lateral > 0.0 ? near_factor : far_factor;
    if (lateral == 0.0) {
        left_factor = near_factor;
        right_factor = near_factor;
    }
    float left_gain = left_factor * left_factor;
    float right_gain = right_factor * right_factor;

    depositChannel(
        center_sample_position + half_itd_samples, 0u, kind, low * left_gain, high * left_gain
    );
    depositChannel(
        center_sample_position - half_itd_samples, 1u, kind, low * right_gain, high * right_gain
    );
}
