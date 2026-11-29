// -----------------------------------------------------------------------------
// Listener-space spatialization and energy deposition
// -----------------------------------------------------------------------------

// Atomically adds one kind of band values to a sample. The phase-weighted
// kinds may be negative; zeros are skipped.
void depositValues(uint sample_index, uint channel, uint kind, vec4 low, vec4 high) {
    uint base = energyIndex(sample_index, channel, kind, 0u);
    for (uint band = 0u; band < 4u; ++band) {
        if (low[band] != 0.0) {
            atomicAdd(ir_energy.values[base + band], low[band]);
        }
        if (high[band] != 0.0) {
            atomicAdd(ir_energy.values[base + 4u + band], high[band]);
        }
    }
}

// Adds one ear's band energies to the sample nearest the arrival time.
// Coherent arrivals also add their energy times cos and sin of their phase,
// from which synthesis recovers each arrival's mean phase. Contributions
// outside the configured IR are dropped.
void depositChannel(
    float sample_position,
    uint channel,
    uint kind,
    vec4 low,
    vec4 high,
    vec4 phase_low,
    vec4 phase_high
) {
    if (!finiteFloat(sample_position)
        || sample_position < -0.5
        || sample_position >= float(pc.sample_count) - 0.5) {
        return;
    }
    uint sample_index = uint(floor(sample_position + 0.5));
    low = max(low, vec4(0.0));
    high = max(high, vec4(0.0));
    depositValues(sample_index, channel, kind, low, high);
    if (kind == ENERGY_COHERENT) {
        depositValues(
            sample_index, channel, ENERGY_COHERENT_COS, low * cos(phase_low), high * cos(phase_high)
        );
        depositValues(
            sample_index, channel, ENERGY_COHERENT_SIN, low * sin(phase_low), high * sin(phase_high)
        );
    }
}

// Deposits one arrival's band energies (bands 0-3 in `low`, 4-7 in `high`)
// with its pressure phase per band. Stereo output is spatialized by the
// analytic head model; its ear factors act on pressure, so they are squared
// before scaling energy.
void depositEnergy(
    float path_length,
    vec3 listener_arrival_direction,
    uint kind,
    vec4 low,
    vec4 high,
    vec4 phase_low,
    vec4 phase_high
) {
    if (!finiteFloat(path_length)
        || path_length < 0.0
        || path_length > pc.maximum_path_length
        || any(isnan(low)) || any(isinf(low))
        || any(isnan(high)) || any(isinf(high))
        || any(isnan(phase_low)) || any(isinf(phase_low))
        || any(isnan(phase_high)) || any(isinf(phase_high))) {
        return;
    }

    // Air absorbs exp(-m d) of the energy over the whole acoustic length, which
    // every arrival carries, so it is applied once here.
    low *= exp(-pc.air_absorption_low * path_length);
    high *= exp(-pc.air_absorption_high * path_length);

    float center_sample_position =
        path_length / max(pc.speed_of_sound, RAY_EPSILON) * float(pc.sample_rate);

    if (pc.output_channels == OUTPUT_CHANNELS_MONO) {
        depositChannel(center_sample_position, 0u, kind, low, high, phase_low, phase_high);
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
    float left_gain = left_factor * left_factor;
    float right_gain = right_factor * right_factor;

    depositChannel(
        center_sample_position + half_itd_samples,
        0u,
        kind,
        low * left_gain,
        high * left_gain,
        phase_low,
        phase_high
    );
    depositChannel(
        center_sample_position - half_itd_samples,
        1u,
        kind,
        low * right_gain,
        high * right_gain,
        phase_low,
        phase_high
    );
}

// Evaluates the direct path listener -> source exactly, with energy 1/d^2 in
// every band. A direct path crossing a diffraction strip is blocked: the
// listener rays crossing that strip carry it instead, so UBD deflection shapes
// it like any other path near that edge.
void evaluateDirectPath() {
    vec3 to_source = pc.source_position - pc.listener_position;
    float distance_to_source = length(to_source);
    if (!finiteFloat(distance_to_source) || distance_to_source <= DIRECTION_EPSILON) {
        return;
    }
    vec3 source_direction = to_source / distance_to_source;
    vec4 transmittance_low;
    vec4 transmittance_high;
    vec4 phase_low;
    vec4 phase_high;
    if (!traceVisibility(
            pc.listener_position + source_direction * RAY_EPSILON,
            source_direction,
            distance_to_source,
            transmittance_low,
            transmittance_high,
            phase_low,
            phase_high
        )) {
        return;
    }
    // Invocation zero evaluates this once; it is not a listener-sphere Monte
    // Carlo sample, so it does not receive the 4*PI/N term.
    float energy = 1.0 / (distance_to_source * distance_to_source);
    depositEnergy(
        distance_to_source,
        source_direction,
        ENERGY_COHERENT,
        transmittance_low * energy,
        transmittance_high * energy,
        phase_low,
        phase_high
    );
}
