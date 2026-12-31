#version 430

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer InputA {
    uint a[];
};

layout(std430, binding = 1) readonly buffer InputB {
    uint b[];
};

layout(std430, binding = 2) writeonly buffer OutputC {
    uint c[];
};

uniform int count;
uniform float alpha;

// Decode positive E4M3FN magnitude (0–126).
float decodeMagnitude(uint x)
{
    uint exponent = (x >> 3u) & 15u;
    uint mantissa = x & 7u;

    if (exponent == 0u)
        return float(mantissa) * 0.001953125; // 2^-9

    return (1.0 + float(mantissa) * 0.125)
         * exp2(float(exponent) - 7.0);
}

// FP8 -> FP32
float decodeFP8(uint x)
{
    x &= 255u;

    uint magnitude = x & 127u;

    // E4M3FN NaN
    if (magnitude == 127u)
        return uintBitsToFloat(0x7fc00000u);

    float value = decodeMagnitude(magnitude);

    return (x & 128u) != 0u ? -value : value;
}

// FP32 -> FP8 E4M3FN
// Round to nearest, ties to even.
uint encodeFP8(float value)
{
    uint bits = floatBitsToUint(value);
    uint sign = (bits >> 24u) & 128u;

    float magnitude = abs(value);

    // NaN and overflow.
    if (isnan(value) || magnitude > 464.0)
        return sign | 127u;

    // Largest finite E4M3FN value.
    if (magnitude >= 448.0)
        return sign | 126u;

    // Find adjacent representable values.
    uint lo = 0u;
    uint hi = 126u;

    while (hi - lo > 1u)
    {
        uint mid = (lo + hi) / 2u;

        if (decodeMagnitude(mid) <= magnitude)
            lo = mid;
        else
            hi = mid;
    }

    float lower = decodeMagnitude(lo);
    float upper = decodeMagnitude(hi);

    float dLo = magnitude - lower;
    float dHi = upper - magnitude;

    uint result;

    if (dLo < dHi)
        result = lo;
    else if (dHi < dLo)
        result = hi;
    else
        result = ((lo & 1u) == 0u) ? lo : hi;

    return sign | result;
}

// Extract one FP8 value from a packed uint.
float unpackFP8(uint word, uint lane)
{
    uint byteValue = (word >> (lane * 8u)) & 255u;
    return decodeFP8(byteValue);
}

void main()
{
    uint word = gl_GlobalInvocationID.x;
    uint base = word * 4u;

    if (base >= uint(count))
        return;

    uint av = a[word];
    uint bv = b[word];

    uint result = 0u;

    for (uint lane = 0u; lane < 4u; ++lane)
    {
        if (base + lane >= uint(count))
            break;

        float x = unpackFP8(av, lane);
        float y = unpackFP8(bv, lane);

        float z = x + alpha * y;

        uint encoded = encodeFP8(z);

        result |= (encoded & 255u) << (lane * 8u);
    }

    c[word] = result;
}