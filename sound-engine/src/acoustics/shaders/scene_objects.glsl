// Active-object table and triangle fetch shared by the surface hit stages.
// Stages including this need GL_EXT_buffer_reference, GL_EXT_scalar_block_layout
// and GL_EXT_shader_explicit_arithmetic_types_int64.

struct SceneObject {
    uint material_index;
    uint indexed;
    uint _pad0;
    uint _pad1;
    uint64_t vertex_address;
    uint64_t index_address;
    mat4 object_to_world;
};

layout(std430, set = 0, binding = 2) readonly buffer SceneObjectBuffer {
    SceneObject objects[];
} scene_objects;

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer VertexBuffer {
    float values[];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer IndexBuffer {
    uint values[];
};

vec3 loadVertex(VertexBuffer vertices, uint vertex_index) {
    uint base = vertex_index * 3u;
    return vec3(vertices.values[base], vertices.values[base + 1u], vertices.values[base + 2u]);
}

// Loads a triangle's object-space vertices, or returns false for an object
// without vertex storage. Device addresses keep vertex/index arrays out of the
// descriptor set and must remain alive with the scene resources.
bool loadObjectTriangle(SceneObject object, uint primitive, out vec3 p0, out vec3 p1, out vec3 p2) {
    p0 = vec3(0.0);
    p1 = vec3(0.0);
    p2 = vec3(0.0);
    if (object.vertex_address == 0ul) {
        return false;
    }
    VertexBuffer vertices = VertexBuffer(object.vertex_address);
    uint i0 = primitive * 3u;
    uint i1 = i0 + 1u;
    uint i2 = i0 + 2u;
    if (object.indexed != 0u) {
        IndexBuffer indices = IndexBuffer(object.index_address);
        i0 = indices.values[i0];
        i1 = indices.values[i1];
        i2 = indices.values[i2];
    }
    p0 = loadVertex(vertices, i0);
    p1 = loadVertex(vertices, i1);
    p2 = loadVertex(vertices, i2);
    return true;
}
