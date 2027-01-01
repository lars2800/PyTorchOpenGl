#version 430 core

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer Input { uint x[]; };
layout(std430, binding = 1) readonly buffer Mean { uint mean[]; };
layout(std430, binding = 2) readonly buffer Variance { uint variance[]; };
layout(std430, binding = 3) readonly buffer Weight { uint weight[]; };
layout(std430, binding = 4) readonly buffer Bias { uint bias[]; };

layout(std430, binding = 5) writeonly buffer Output { uint y[]; };

uniform int count;
uniform int channels;
uniform int spatial;
uniform float eps;
uniform bool hasWeight;
uniform bool hasBias;

void main() {
    uint word = gl_GlobalInvocationID.x;
    uint base = word * 2u;

    if (base >= uint(count))
        return;

    // Unpack two FP16 values into FP32
    vec2 xv = unpackHalf2x16(x[word]);

    uint i0 = base;
    uint i1 = base + 1u;

    int c0 = (int(i0) / spatial) % channels;

    float gamma0 = 1.0;
    float beta0 = 0.0;

    float m0 = unpackHalf2x16(mean[c0 / 2])[c0 % 2];
    float v0 = unpackHalf2x16(variance[c0 / 2])[c0 % 2];

    if (hasWeight)
        gamma0 = unpackHalf2x16(weight[c0 / 2])[c0 % 2];

    if (hasBias)
        beta0 = unpackHalf2x16(bias[c0 / 2])[c0 % 2];

    float invstd0 = inversesqrt(v0 + eps);

    float y0 = (xv.x - m0) * invstd0 * gamma0 + beta0;

    float y1 = 0.0;

    if (i1 < uint(count)) {
        int c1 = (int(i1) / spatial) % channels;

        float m1 = unpackHalf2x16(mean[c1 / 2])[c1 % 2];
        float v1 = unpackHalf2x16(variance[c1 / 2])[c1 % 2];

        float gamma1 = 1.0;
        float beta1 = 0.0;

        if (hasWeight)
            gamma1 = unpackHalf2x16(weight[c1 / 2])[c1 % 2];

        if (hasBias)
            beta1 = unpackHalf2x16(bias[c1 / 2])[c1 % 2];

        float invstd1 = inversesqrt(v1 + eps);

        y1 = (xv.y - m1) * invstd1 * gamma1 + beta1;
    }

    // Pack two FP16 results into one uint32
    y[word] = packHalf2x16(vec2(y0, y1));
}