#version 450

// Converts the traced per-sample energy IR to pressure in place.
//
// Ray generation accumulates nonnegative path energies into each sample with
// float atomics. Energies of independent arrivals add, so the pressure of a
// sample is the square root of its summed energy. Both channels are converted;
// mono output leaves the right channel at zero, which stays zero.

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) buffer IrBuffer {
	float values[];
} ir;

layout(push_constant) uniform Params {
	// Number of floats to convert: two per stereo sample.
	uint value_count;
} params;

void main() {
	uint index = gl_GlobalInvocationID.x;
	if (index >= params.value_count) {
		return;
	}
	// Atomic accumulation only adds nonnegative energies; the clamp guards
	// against a rounding residue rather than a meaningful negative value.
	ir.values[index] = sqrt(max(ir.values[index], 0.0));
}
