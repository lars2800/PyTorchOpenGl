#version 430 core

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer A { uint a[]; };
layout(std430, binding = 1) readonly buffer B { uint b[]; };
layout(std430, binding = 2) writeonly buffer C { uint c[]; };

uniform int count;
uniform float alpha;

void main() {
    uint word = gl_GlobalInvocationID.x;
    uint base = word * 2u;
    if (base >= uint(count)) return;

    vec2 x = unpackHalf2x16(a[word]);
    vec2 y = unpackHalf2x16(b[word]);
    vec2 result = x + alpha * y;
    if (base + 1u >= uint(count)) result.y = 0.0;
    c[word] = packHalf2x16(result);
}
