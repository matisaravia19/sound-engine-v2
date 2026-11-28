// -----------------------------------------------------------------------------
// Surface reflection
// -----------------------------------------------------------------------------

// Reflects a path at a surface. Every band keeps the reflected energy fraction;
// the path then continues diffusely with probability equal to the scattering
// coefficient and specularly otherwise. Choosing in proportion to the energy
// fractions leaves the sampled path with no extra weight. `normal` faces the
// incident path, so both continuations leave on the incident side.
bool reflectAtSurface(
    SceneMaterial material,
    vec3 incoming_direction,
    vec3 normal,
    inout uint random_state,
    inout vec4 energy_low,
    inout vec4 energy_high,
    out vec3 outgoing_direction,
    out bool diffuse
) {
    float reflection = clamp(material.reflection, 0.0, 1.0);
    if (reflection <= 0.0) {
        return false;
    }
    energy_low *= reflection;
    energy_high *= reflection;
    diffuse = randomFloat(random_state) < material.scattering;
    outgoing_direction = diffuse
        ? cosineHemisphereDirection(normal, random_state)
        : reflect(incoming_direction, normal);
    return finiteVector(outgoing_direction) && dot(outgoing_direction, normal) > 0.0;
}
