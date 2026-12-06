// -----------------------------------------------------------------------------
// Surface reflection
// -----------------------------------------------------------------------------
//
// A surface reflects the pressure factor R of a plane wave at the angle it
// meets it, from its admittances (surfaceResponse in materials.glsl): a
// share s of that energy (the scattering coefficient) diffusely (Lambert)
// and 1 - s specularly. A transmissive object also lets T through, on
// entering it. A path's amplitude takes the factor of what it does: the
// mirror part sqrt(1 - s) R at R's phase, the part passing through T. A
// diffuse reflection has no definite phase: it takes sqrt(s |R_in| |R_out|)
// with a random sign.
//
// Known limitation: the factors depend on the angle, and a path continuing
// past a surface takes them at its own incidence angle. Only the connection
// to the source evaluates the mirror part at the exact mirror path's angle.
// At low frequencies that connection's Fresnel zone accepts paths far from
// the exact one, so an arrival with several bounces, or through a
// transmissive object, takes its earlier factors averaged over a spread of
// angles rather than at the image path's angles. Factors that change little
// with angle (real admittances fitted to absorption tables) hide it; strongly
// angle-dependent ones show it below a few hundred hertz.
//
// Paths continue past a surface by splitting (see continueFromSurface in
// path_loop.glsl): the mirror part and the part passing through always go on,
// each with exactly its own factor, so the echoes they form come out the same
// in every trace. Only the diffuse part, which has a random phase anyway, is
// sampled. Connections to the source evaluate the response explicitly: the
// Lambert part directly, and the specular part through its Fresnel zone
// (specularWeights), since an exact mirror direction is never hit by a
// sampled ray.

// Random +1 or -1: the sign of a diffusely scattered piece of sound.
float randomSign(inout uint random_state) {
    return randomFloat(random_state) < 0.5 ? -1.0 : 1.0;
}

// Diffuse share of the energy a path's reflection sends on, weighted by the
// energy the path carries in each band and reflects at its incidence angle
// (`reflection`): the chance that the path sets aside a diffuse branch. One
// direction serves all bands, so the branch's amplitude takes each band's
// diffuse factor over this chance.
float diffuseShare(SceneMaterial material, BandAmplitude amplitude, BandAmplitude reflection) {
    float reflected = 0.0;
    float diffuse = 0.0;
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        float power = bandPower(amplitude, band) * bandPower(reflection, band);
        reflected += power;
        diffuse += power * material.scattering[band];
    }
    if (!(reflected > 0.0)) {
        return 0.0;
    }
    return clamp(diffuse / reflected, 0.0, 1.0);
}

// Error function, Abramowitz and Stegun 7.1.26 (absolute error below 1.5e-7).
float erfApprox(float x) {
    float t = 1.0 / (1.0 + 0.3275911 * abs(x));
    float poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
        + t * (-1.453152027 + t * 1.061405429))));
    return sign(x) * (1.0 - poly * exp(-x * x));
}

// Share of a von Mises-Fisher lobe of concentration `kappa` that lies below a
// plane its axis points into, at elevation asin(`sin_elevation`) below the
// plane's horizon. Exact when the axis is normal to the plane, 1 / (1 + e^-k),
// and a Gaussian in the axis's tilt otherwise, whose width was fitted to the
// exact share; within 0.6% of it for every width and tilt, and always between
// one half and one.
float planeShareOfLobe(float kappa, float sin_elevation) {
    float width = sqrt(0.5 * kappa * (1.0 - exp(-kappa / 3.0)));
    float normal_share = 1.0 / (1.0 + exp(-kappa));
    return 0.5 + (normal_share - 0.5) * erfApprox(sin_elevation * width) / erfApprox(width);
}

// Pressure per band that the specular part of a reflection at `position`
// sends from the source to the path, as a weight on the path's amplitude.
//
// A mirror reflection is not formed at one point: by Huygens' principle it is
// the sum of the wavelets from its Fresnel zone, the patch of surface where the
// path is within half a wavelength of the mirror path. Its radius is
//     r_F^2 = lambda d1 d2 / (d1 + d2)
// for distances d1, d2 from the mirror point to both ends. Seen from the
// point the sound spreads from, at distance d1, the zone fills a cone of about
// r_F^2 / d1^2 steradians around the direction of the mirror point, on any
// plane: an oblique plane stretches the zone by 1 / cos, and the cone's
// projection onto it by exactly as much.
//
// The reflection's amplitude, 1 / D for an unfolded path length D, is spread
// over that cone by a lobe g of directions: a von Mises-Fisher distribution,
// for narrow cones the Gaussian exp(-PI theta^2 / a) / a over the cone's solid
// angle a. Only directions toward the plane can hit it, so g is normalized
// over them: divided by the share M of the lobe that points at the plane
// (planeShareOfLobe), between one half and one. A path leaving in a direction
// is a sample of the lobe, and paths stand for equal solid angles (the caller
// applies that measure, 4*PI/N), so the weight g / (M D) sums to 1 / D over
// all hits of an infinite plane, at every frequency. Every hit adds into the
// same delay, so the shares add up to one arrival. On a finite surface part
// of the cone misses it, which is the low-frequency loss of small reflectors.
//
// The lobe lives in directions, not on the surface, so a hit at a grazing
// angle far from the mirror point gets no extra weight. And it is never
// narrower than the solid angle the path itself stands for (`ray_solid_angle`,
// see `ListenerPath`), so no single path claims more than about twice the
// whole reflection. For paths from the listener that is far below the Fresnel
// cone and changes nothing; a path from an edge point or a rough bounce stands
// for a wide cone, and blurs the reflection over it instead of rarely hitting a
// small high-frequency zone with a huge weight.
//
// Known approximation: a cone wider than a steradian or so (low frequencies
// close to a wall) reaches farther toward grazing directions than the zone on
// the surface does, so a large finite wall returns slightly less than the
// image amplitude (3.5% at 62.5 Hz for a 40 m wall about a metre away).
//
// `spreading_distance` is the unfolded distance back to the point the sound
// spreads from: the listener, or the last diffuse vertex. The
// mirror point is found from the plane through `position` alone, reflecting
// the source once; no earlier vertex is revisited. `mirror_length` returns the
// unfolded length from that point to the source through the mirror point: the
// delay of the reflection, which every hit in its zone shares.
// `mirror_cosine` returns the cosine of the angle the mirror path meets the
// plane at: the reflection forms at the mirror point, so its factor is
// evaluated at that angle rather than at the hit's own.
void specularWeights(
    vec3 position,
    vec3 normal,
    vec3 incoming_direction,
    float spreading_distance,
    float ray_solid_angle,
    out float weights[BAND_COUNT],
    out float mirror_length,
    out float mirror_cosine
) {
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        weights[band] = 0.0;
    }
    mirror_length = 0.0;
    mirror_cosine = 1.0;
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

    // 1 - cos of the angle between the path and the mirror direction, from
    // the chord between them, which keeps its precision near zero.
    vec3 chord = incoming_direction - unfolded / total;
    float one_minus_cos = 0.5 * dot(chord, chord);
    float cone_scale = from_mirror / (to_mirror * total);
    // Sine of the mirror direction's elevation over the plane's horizon,
    // which is the cosine of its angle of incidence.
    float sin_elevation = (origin_height + source_height) / total;
    mirror_cosine = sin_elevation;
    for (uint band = 0u; band < BAND_COUNT; ++band) {
        float cone = max(pc.speed_of_sound / bandCenterHz(band) * cone_scale, ray_solid_angle);
        // A lobe wider than the sphere is uniform anyway; the floor keeps
        // 1 - exp(-2 kappa) accurate in single precision.
        float kappa = max(TWO_PI / cone, 1.0e-3);
        float exponent = kappa * one_minus_cos;
        float lobe = exponent > WINDOW_TAIL_EXPONENT
            ? 0.0
            : kappa * exp(-exponent) / (TWO_PI * (1.0 - exp(-2.0 * kappa)));
        weights[band] = lobe / (planeShareOfLobe(kappa, sin_elevation) * total);
    }
}
