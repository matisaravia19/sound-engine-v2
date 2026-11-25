// -----------------------------------------------------------------------------
// Listener-space spatialization and IR deposition
// -----------------------------------------------------------------------------

// Atomically adds one ear contribution to the sample nearest its arrival
// time. Pressure adds linearly, so every arrival keeps its exact amplitude;
// only its timing is rounded, by at most half a sample. Contributions outside
// the configured IR are dropped.
void depositChannel(float sample_position, float amplitude, uint channel) {
    if (!finiteFloat(sample_position)
        || !finiteFloat(amplitude)
        || sample_position < -0.5
        || sample_position >= float(pc.sample_count) - 0.5) {
        return;
    }

    uint sample_index = uint(floor(sample_position + 0.5));
    if (channel == 0u) {
        atomicAdd(ir.samples[sample_index].left, amplitude);
    } else {
        atomicAdd(ir.samples[sample_index].right, amplitude);
    }
}

// Converts geometric length to a fractional sample position and applies the
// output mode's listener-space spatialization before IR deposition.
void depositPressure(
    float total_path_length,
    float amplitude,
    vec3 listener_arrival_direction
) {
    if (!finiteFloat(total_path_length)
        || !finiteFloat(amplitude)
        || total_path_length < 0.0
        || total_path_length > pc.maximum_path_length) {
        return;
    }

    float center_sample_position =
        total_path_length / max(pc.speed_of_sound, RAY_EPSILON) * float(pc.sample_rate);
    if (!finiteFloat(center_sample_position) || center_sample_position < 0.0) {
        return;
    }

    if (pc.output_channels == OUTPUT_CHANNELS_MONO) {
        depositChannel(center_sample_position, amplitude, 0u);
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
        // Preserve the existing equal-power stereo panner exactly.
        float left_factor = sqrt(0.5 * (1.0 - lateral));
        float right_factor = sqrt(0.5 * (1.0 + lateral));
        depositChannel(center_sample_position, amplitude * left_factor, 0u);
        depositChannel(center_sample_position, amplitude * right_factor, 1u);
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

    depositChannel(center_sample_position + half_itd_samples, amplitude * left_factor, 0u);
    depositChannel(center_sample_position - half_itd_samples, amplitude * right_factor, 1u);
}

// Evaluates the deterministic zero-vertex path listener -> source.

void evaluateDirectPath() {
    vec3 to_source = pc.source_position - pc.listener_position;
    float distance_to_source = length(to_source);
    if (!finiteFloat(distance_to_source)) {
        return;
    }
    vec3 source_direction = distance_to_source > DIRECTION_EPSILON
        ? to_source / distance_to_source
        : vec3(0.0);
    if (!traceVisibility(
        pc.listener_position + source_direction * RAY_EPSILON,
        source_direction,
        distance_to_source
    )) {
        return;
    }
    // A clear direct path still loses lit-side knife-edge pressure to every
    // edge it passes close to; a blocked one is reached through edge bends.
    float transmittance = segmentEdgeTransmittance(
        pc.listener_position,
        pc.source_position,
        NO_EDGE
    );
    // The direct path is evaluated exactly once by invocation zero and is not a
    // listener-sphere Monte Carlo sample, so it does not receive the 4*PI/N term.
    float spreading = 1.0 / max(distance_to_source, RAY_EPSILON);
    depositPressure(
        distance_to_source,
        pc.source_amplitude * spreading * transmittance,
        source_direction
    );
}
