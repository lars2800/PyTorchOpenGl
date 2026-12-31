#version 430 core

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer Input {
    float x[];
};

layout(std430, binding = 1) readonly buffer Mean {
    float mean[];
};

layout(std430, binding = 2) readonly buffer Variance {
    float variance[];
};

layout(std430, binding = 3) readonly buffer Weight {
    float weight[];
};

layout(std430, binding = 4) readonly buffer Bias {
    float bias[];
};

layout(std430, binding = 5) writeonly buffer Output {
    float y[];
};

uniform int count;
uniform int channels;
uniform int spatial;
uniform float eps;
uniform bool hasWeight;
uniform bool hasBias;

void main() {
    uint i = gl_GlobalInvocationID.x;

    if (i >= uint(count))
        return;

    int c = (int(i) / spatial) % channels;

    float gamma = 1.0;
    float beta = 0.0;

    if (hasWeight)
        gamma = weight[c];

    if (hasBias)
        beta = bias[c];

    float invstd = inversesqrt(variance[c] + eps);

    y[i] = (x[i] - mean[c]) * invstd * gamma + beta;
}