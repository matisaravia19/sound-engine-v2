// -----------------------------------------------------------------------------
// Surface reflection
// -----------------------------------------------------------------------------
//
// A surface reflects R = 1 - absorption of the incident energy: a fraction s
// (the scattering coefficient) diffusely (Lambert) and 1 - s specularly. A
// transmissive object also lets a part T of its absorption through, on
// entering it. All are given per octave band.
//
// Paths continue by sampling this response. Their connections to the source
// evaluate it explicitly: the Lambert part directly, and the specular part
// through its Fresnel zone (connectSpecularToSource), since an exact mirror
// direction is never hit by a sampled ray.

// Continues a path at a surface it enters. Every band keeps its transmitted
// and reflected energy; the path then passes straight through, or reflects
// diffusely or specularly. One direction serves all bands, so each choice is
// made with its energy-weighted share p, and each band is reweighted by its
// own fraction over p to keep its expected energy: T / p_t when transmitted,
// then s / p or (1 - s) / (1 - p) for the diffuse or specular reflection.
// When a fraction is equal in every band its weight is one. `normal` faces
// the incident path, so reflections leave on the incident side.
bool interactAtSurface(
    SceneMaterial material,
    vec3 incoming_direction,
    vec3 normal,
    inout uint random_state,
    inout vec4 energy_low,
    inout vec4 energy_high,
    out vec3 outgoing_direction,
    out bool diffuse,
    out bool transmitted
) {
    diffuse = false;
    transmitted = false;
    outgoing_direction = incoming_direction;
    vec4 transmitted_low = energy_low * clamp(material.transmission_low, 0.0, 1.0);
    vec4 transmitted_high = energy_high * clamp(material.transmission_high, 0.0, 1.0);
    energy_low *= clamp(material.reflection_low, 0.0, 1.0);
    energy_high *= clamp(material.reflection_high, 0.0, 1.0);
    float total = dot(energy_low, vec4(1.0)) + dot(energy_high, vec4(1.0));
    float transmitted_total = dot(transmitted_low, vec4(1.0)) + dot(transmitted_high, vec4(1.0));
    if (!(total + transmitted_total > 0.0)) {
        return false;
    }
    float transmission_probability = transmitted_total / (total + transmitted_total);
    transmitted = randomFloat(random_state) < transmission_probability;
    if (transmitted) {
        energy_low = transmitted_low / transmission_probability;
        energy_high = transmitted_high / transmission_probability;
        return true;
    }
    energy_low /= 1.0 - transmission_probability;
    energy_high /= 1.0 - transmission_probability;
    total /= 1.0 - transmission_probability;
    vec4 scattering_low = clamp(material.scattering_low, 0.0, 1.0);
    vec4 scattering_high = clamp(material.scattering_high, 0.0, 1.0);
    float diffuse_probability = clamp(
        (dot(energy_low, scattering_low) + dot(energy_high, scattering_high)) / total,
        0.0,
        1.0
    );
    diffuse = randomFloat(random_state) < diffuse_probability;
    if (diffuse) {
        energy_low *= scattering_low / diffuse_probability;
        energy_high *= scattering_high / diffuse_probability;
    } else {
        energy_low *= (1.0 - scattering_low) / (1.0 - diffuse_probability);
        energy_high *= (1.0 - scattering_high) / (1.0 - diffuse_probability);
    }
    outgoing_direction = diffuse
        ? cosineHemisphereDirection(normal, random_state)
        : reflect(incoming_direction, normal);
    return finiteVector(outgoing_direction) && dot(outgoing_direction, normal) > 0.0;
}

// Energy per band that the specular part of a reflection at `position` sends
// from the source to the path, as a weight on the path's energy.
//
// A mirror reflection is not formed at one point: by Huygens' principle it is
// the sum of the wavelets from its Fresnel zone, the patch of surface where the
// path is within half a wavelength of the mirror path. Its radius is
//     r_F^2 = lambda d1 d2 / (d1 + d2)
// for distances d1, d2 from the mirror point to both ends, and on an oblique
// plane the zone stretches by 1 / cos(theta) in the plane of incidence.
//
// The reflection's energy, 1 / D^2 for an unfolded path length D, is spread
// over the zone by a normalized Gaussian window g, whose integral over the
// plane is one (its effective area, r_F^2 / cos, matches the stationary-phase
// value of the Fresnel integral). A path hitting the plane at a point is a
// sample of the window: ray hits land with area density cos_in / d^2 per unit
// solid angle at the spreading origin, so the weight
//     g * d^2 / cos_in / D^2
// sums to 1 / D^2 over all hits of an infinite plane, at every frequency.
// On a finite surface the window spills over its border, which is the
// low-frequency loss of small reflectors.
//
// `spreading_distance` is the unfolded distance back to the point the energy
// spreads from: the listener, or the last diffuse or edge vertex. The mirror
// point is found from the plane through `position` alone, reflecting the
// source once; no earlier vertex is revisited. `mirror_length` returns the
// unfolded length from that point to the source through the mirror point:
// the delay of the reflection, which every hit in its zone shares.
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

    float jacobian = spreading_distance * spreading_distance / cos_in / (total * total);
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
