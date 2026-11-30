// -----------------------------------------------------------------------------
// Surface reflection
// -----------------------------------------------------------------------------
//
// A surface reflects R = 1 - absorption of the incident energy: a fraction s
// (the scattering coefficient) diffusely (Lambert) and 1 - s specularly. A
// transmissive object also lets a part T of its absorption through, on
// entering it. All are given per octave band, and a path's amplitude takes
// the square root of the energy fraction of what it does, at that part's
// phase. A diffuse reflection has no definite phase: it takes a random sign.
//
// Paths continue by sampling this response. Their connections to the source
// evaluate it explicitly: the Lambert part directly, and the specular part
// through its Fresnel zone (specularWeights), since an exact mirror direction
// is never hit by a sampled ray.

// Random +1 or -1: the sign of a diffusely scattered piece of sound.
float randomSign(inout uint random_state) {
    return randomFloat(random_state) < 0.5 ? -1.0 : 1.0;
}

// Continues a path at a surface it enters. One direction serves all bands, so
// each choice (pass through, then reflect diffusely or specularly) is made
// with its energy-weighted share p, and the amplitude takes that part's
// factor over p, keeping its expected value. `normal` faces the incident
// path, so reflections leave on the incident side.
bool interactAtSurface(
    SceneMaterial material,
    vec3 incoming_direction,
    vec3 normal,
    inout uint random_state,
    inout BandAmplitude amplitude,
    out vec3 outgoing_direction,
    out bool diffuse,
    out bool transmitted
) {
    diffuse = false;
    transmitted = false;
    outgoing_direction = incoming_direction;
    vec4 power_low = powerLow(amplitude);
    vec4 power_high = powerHigh(amplitude);
    vec4 reflection_low = clamp(material.reflection_low, 0.0, 1.0);
    vec4 reflection_high = clamp(material.reflection_high, 0.0, 1.0);
    float reflected = dot(power_low, reflection_low) + dot(power_high, reflection_high);
    float transmitted_energy = dot(power_low, clamp(material.transmission_low, 0.0, 1.0))
        + dot(power_high, clamp(material.transmission_high, 0.0, 1.0));
    if (!(reflected + transmitted_energy > 0.0)) {
        return false;
    }
    float transmission_probability = transmitted_energy / (reflected + transmitted_energy);
    transmitted = randomFloat(random_state) < transmission_probability;
    if (transmitted) {
        amplitude = scaled(
            multiplied(amplitude, transmissionAmplitude(material)), 1.0 / transmission_probability
        );
        return true;
    }
    float diffuse_probability = clamp(
        (dot(power_low, reflection_low * clamp(material.scattering_low, 0.0, 1.0))
            + dot(power_high, reflection_high * clamp(material.scattering_high, 0.0, 1.0)))
            / reflected,
        0.0,
        1.0
    );
    diffuse = randomFloat(random_state) < diffuse_probability;
    if (diffuse) {
        float weight = randomSign(random_state)
            / ((1.0 - transmission_probability) * diffuse_probability);
        amplitude = scaled(
            scaled(amplitude, diffuseAmplitudeLow(material), diffuseAmplitudeHigh(material)), weight
        );
    } else {
        amplitude = scaled(
            multiplied(amplitude, specularAmplitude(material)),
            1.0 / ((1.0 - transmission_probability) * (1.0 - diffuse_probability))
        );
    }
    outgoing_direction = diffuse
        ? cosineHemisphereDirection(normal, random_state)
        : reflect(incoming_direction, normal);
    return finiteVector(outgoing_direction) && dot(outgoing_direction, normal) > 0.0;
}

// Pressure per band that the specular part of a reflection at `position`
// sends from the source to the path, as a weight on the path's amplitude.
//
// A mirror reflection is not formed at one point: by Huygens' principle it is
// the sum of the wavelets from its Fresnel zone, the patch of surface where the
// path is within half a wavelength of the mirror path. Its radius is
//     r_F^2 = lambda d1 d2 / (d1 + d2)
// for distances d1, d2 from the mirror point to both ends, and on an oblique
// plane the zone stretches by 1 / cos(theta) in the plane of incidence.
//
// The reflection's amplitude, 1 / D for an unfolded path length D, is spread
// over the zone by a normalized Gaussian window g, whose integral over the
// plane is one (its effective area, r_F^2 / cos, matches the stationary-phase
// value of the Fresnel integral). A path hitting the plane at a point is a
// sample of the window: ray hits land with area density cos_in / d^2 per unit
// solid angle at the spreading origin, so the weight
//     g * d^2 / cos_in / D
// sums to 1 / D over all hits of an infinite plane, at every frequency. Every
// hit adds into the same delay, so the shares add up to one arrival. On a
// finite surface the window spills over its border, which is the
// low-frequency loss of small reflectors.
//
// `spreading_distance` is the unfolded distance back to the point the sound
// spreads from: the listener, or the last diffuse vertex. The mirror point is
// found from the plane through `position` alone, reflecting the source once;
// no earlier vertex is revisited. `mirror_length` returns the unfolded length
// from that point to the source through the mirror point: the delay of the
// reflection, which every hit in its zone shares.
void specularWeights(
    vec3 position,
    vec3 normal,
    vec3 incoming_direction,
    float spreading_distance,
    out vec4 weight_low,
    out vec4 weight_high,
    out float mirror_length
) {
    weight_low = vec4(0.0);
    weight_high = vec4(0.0);
    mirror_length = 0.0;
    float cos_in = -dot(incoming_direction, normal);
    float source_height = dot(pc.source_position - position, normal);
    if (cos_in <= DIRECTION_EPSILON || source_height <= RAY_EPSILON
        || spreading_distance <= RAY_EPSILON) {
        return;
    }
    vec3 origin = position - incoming_direction * spreading_distance;
    vec3 image = pc.source_position - 2.0 * source_height * normal;
    float origin_height = spreading_distance * cos_in;
    vec3 unfolded = image - origin;
    float total = length(unfolded);
    mirror_length = total;
    float to_mirror = total * origin_height / (origin_height + source_height);
    float from_mirror = total - to_mirror;
    vec3 mirror_point = origin + unfolded * (origin_height / (origin_height + source_height));
    float cos_mirror = (origin_height + source_height) / total;

    // Offset from the mirror point, compressed by cos in the plane of
    // incidence, where the zone is longer.
    vec3 offset = position - mirror_point;
    vec3 incidence_axis = normalizeOrZero(unfolded - dot(unfolded, normal) * normal);
    float along = dot(offset, incidence_axis);
    float offset_squared = max(dot(offset, offset) - along * along, 0.0)
        + along * along * cos_mirror * cos_mirror;

    float jacobian = spreading_distance * spreading_distance / cos_in / total;
    float zone_scale = to_mirror * from_mirror / total;
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        float zone = pc.speed_of_sound / BAND_CENTER_HZ[band] * zone_scale;
        float exponent = PI * offset_squared / zone;
        float window = exponent > WINDOW_TAIL_EXPONENT
            ? 0.0
            : cos_mirror * exp(-exponent) / zone;
        float weight = window * jacobian;
        if (band < 4u) {
            weight_low[band] = weight;
        } else {
            weight_high[band - 4u] = weight;
        }
    }
}
