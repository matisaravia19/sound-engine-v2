// -----------------------------------------------------------------------------
// Numerical guards and deterministic sampling
// -----------------------------------------------------------------------------

// GLSL normalization of a zero or non-finite vector can poison every later
// calculation with NaNs. Returning zero lets callers terminate that path.
bool finiteFloat(float value) {
    return !isnan(value) && !isinf(value);
}

bool finiteVector(vec3 value) {
    return !any(isnan(value)) && !any(isinf(value));
}

vec3 normalizeOrZero(vec3 value) {
    float length_squared = dot(value, value);
    if (!finiteFloat(length_squared) || length_squared <= DIRECTION_EPSILON * DIRECTION_EPSILON) {
        return vec3(0.0);
    }
    return value * inversesqrt(length_squared);
}

uint hashState(uint value) {
    // This integer avalanche is used both to initialize independent per-ray
    // streams and to advance them. Reproducibility is more important here than
    // cryptographic quality.
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    value ^= value >> 16;
    return value;
}

float randomFloat(inout uint state) {
    state = hashState(state + 0x9e3779b9u);
    return float(state >> 8) * (1.0 / 16777216.0);
}

// The Fibonacci lattice covers the sphere with nearly equal-area directions.
// A seed-dependent global azimuth rotation keeps the distribution stable for a
// fixed seed while allowing callers to choose a different deterministic set.
vec3 fibonacciSphereDirection(uint ray_index, uint ray_count, uint azimuth_rotation) {
    float index = float(ray_index);
    float count = float(max(ray_count, 1u));
    float z = 1.0 - 2.0 * ((index + 0.5) / count);
    float radius = sqrt(max(0.0, 1.0 - z * z));
    // Computing index * golden_angle directly in float loses nearly all
    // azimuth precision once the launch reaches a few million rays: the
    // unreduced product is millions of radians, so adjacent indices quantize
    // to the same handful of angles. Multiplication by 0x61c88647 performs the
    // same golden-ratio rotation modulo 2^32 using exact integer wraparound.
    // Taking the high 24 bits is exactly representable by float and retains a
    // stable, uniformly rotated lattice throughout the supported launch range.
    uint phase = ray_index * 0x61c88647u + azimuth_rotation;
    float phi = TWO_PI * float(phase >> 8) * (1.0 / 16777216.0);
    return vec3(cos(phi) * radius, sin(phi) * radius, z);
}

void orthonormalBasis(vec3 axis, out vec3 tangent, out vec3 bitangent) {
    // Choose a helper that is not almost parallel to the axis; otherwise
    // the cross product loses precision for directions near the world Z axis.
    vec3 helper = abs(axis.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
    tangent = normalize(cross(helper, axis));
    bitangent = cross(axis, tangent);
}

// Cosine-weighted direction about `normal` (Lambert reflection). Its density,
// cos / PI, cancels the Lambert response, so sampled paths need no weight.
vec3 cosineHemisphereDirection(vec3 normal, inout uint random_state) {
    float radius = sqrt(randomFloat(random_state));
    float phi = TWO_PI * randomFloat(random_state);
    float height = sqrt(max(0.0, 1.0 - radius * radius));
    vec3 tangent;
    vec3 bitangent;
    orthonormalBasis(normal, tangent, bitangent);
    return normalizeOrZero(
        tangent * (radius * cos(phi)) + bitangent * (radius * sin(phi)) + normal * height
    );
}

// Error function, Abramowitz & Stegun 7.1.26 (absolute error below 1.5e-7).
float erfApprox(float x) {
    float t = 1.0 / (1.0 + 0.3275911 * abs(x));
    float poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
        + t * (-1.453152027 + t * 1.061405429))));
    float value = 1.0 - poly * exp(-x * x);
    return x < 0.0 ? -value : value;
}

// Standard normal sample (Box-Muller).
float normalSample(inout uint random_state) {
    float radius = sqrt(-2.0 * log(max(randomFloat(random_state), 1.0e-12)));
    return radius * cos(TWO_PI * randomFloat(random_state));
}
