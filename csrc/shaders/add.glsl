#version 430 core

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer A {
    float a[];
};

layout(std430, binding = 1) readonly buffer B {
    float b[];
};

layout(std430, binding = 2) writeonly buffer C {
    float c[];
};

uniform uint count;
uniform float alpha;

void main() {
    uint i = gl_GlobalInvocationID.x;

    if (i >= count)
        return;

    c[i] = a[i] + alpha * b[i];
}