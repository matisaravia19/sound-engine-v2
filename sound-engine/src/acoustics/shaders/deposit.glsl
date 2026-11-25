// -----------------------------------------------------------------------------
// Visibility, listener-space spatialization, and IR energy deposition
// -----------------------------------------------------------------------------

// Atomically adds one ear's energy to the sample nearest its arrival time.
// Energy is not split across neighboring samples: after the per-sample square
// root, a linear split would change the summed pressure by up to sqrt(2)
// depending on the sub-sample offset. Arrival time is therefore rounded to one
// sample. Contributions outside the configured IR are dropped.
void depositChannelEnergy(float sample_position, float energy, uint channel) {
    if (!finiteFloat(sample_position)
        || !finiteFloat(energy)
        || energy <= 0.0
        || sample_position < -0.5
        || sample_position >= float(pc.sample_count) - 0.5) {
        return;
    }

    uint sample_index = uint(floor(sample_position + 0.5));
    if (sample_index >= pc.sample_count) {
        return;
    }
    if (channel == 0u) {
        atomicAdd(ir.samples[sample_index].left, energy);
    } else {
        atomicAdd(ir.samples[sample_index].right, energy);
    }
}

// Converts geometric length to an arrival sample and applies the output mode's
// listener-space spatialization. Every gain is a power ratio, the square of the
// corresponding pressure-domain panner or ILD gain, so ear energies sum to the
// path energy for the stereo panner and the near ear of the binaural model.
void depositEnergy(
    float total_path_length,
    float energy,
    vec3 listener_arrival_direction
) {
    if (!finiteFloat(total_path_length)
        || !finiteFloat(energy)
        || energy <= 0.0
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
        depositChannelEnergy(center_sample_position, energy, 0u);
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
        // Equal-power panner: squared pressure gains 0.5 * (1 -+ lateral).
        depositChannelEnergy(center_sample_position, energy * 0.5 * (1.0 - lateral), 0u);
        depositChannelEnergy(center_sample_position, energy * 0.5 * (1.0 + lateral), 1u);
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
    // far_to_near is a pressure ratio; ear energies use its square.
    float far_to_near = pow(10.0, -pc.max_ild_db * absolute_lateral / 20.0);
    float far_to_near_energy = far_to_near * far_to_near;
    float near_energy = 1.0 / (1.0 + far_to_near_energy);
    float far_energy = far_to_near_energy * near_energy;
    float left_energy = lateral < 0.0 ? near_energy : far_energy;
    float right_energy = lateral > 0.0 ? near_energy : far_energy;
    if (lateral == 0.0) {
        left_energy = near_energy;
        right_energy = near_energy;
    }

    depositChannelEnergy(center_sample_position + half_itd_samples, energy * left_energy, 0u);
    depositChannelEnergy(center_sample_position - half_itd_samples, energy * right_energy, 1u);
}

// Evaluates the deterministic zero-vertex path listener -> source.
// A blocked direct path contributes nothing here: shadow-zone energy arrives
// through edge connections. A clear one still loses lit-side knife-edge energy
// to every edge it passes close to.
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
    float transmittance = segmentEdgeTransmittance(
        pc.listener_position,
        pc.source_position,
        NO_EDGE
    );
    // The direct path is evaluated exactly once by invocation zero and is not a
    // listener-sphere Monte Carlo sample, so it does not receive the 4*PI/N term.
    float distance = max(distance_to_source, RAY_EPSILON);
    float energy = pc.source_amplitude * pc.source_amplitude
        * transmittance
        / (distance * distance);
    depositEnergy(distance_to_source, energy, source_direction);
}
