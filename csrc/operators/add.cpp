#pragma once

#include <climits>

#include <ATen/ATen.h>
#include <torch/library.h>

#include "include/allocator.h"
#include "include/engine.h"
#include "include/shader.h"

at::Tensor custom_add(const at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha) {
    TORCH_CHECK(a.is_contiguous(), "a must be contiguous");
    TORCH_CHECK(b.is_contiguous(), "b must be contiguous");
    TORCH_CHECK(a.sizes() == b.sizes(), "Tensor shapes must match");
    TORCH_CHECK(a.scalar_type() == b.scalar_type(), "Tensor dtypes must match");
    TORCH_CHECK(a.storage_offset() == 0 && b.storage_offset() == 0,"Nonzero storage offsets are unsupported");
    TORCH_CHECK(a.numel() <= INT_MAX, "Tensor is too large");

    const bool fp16 = a.scalar_type() == at::kHalf;
    TORCH_CHECK(a.scalar_type() == at::kFloat || fp16, "Only float32 and float16 are supported");

    auto output = at::empty_like(a);
    if (a.numel() == 0) return output;

    auto& engine = OpenGlEngine::get();
    auto& shaderManager = ShaderManager::get();
    auto* resourceA = getGpuResource(a);
    auto* resourceB = getGpuResource(b);
    auto* resourceC = getGpuResource(output);

    ComputeShader& shader = shaderManager.getShader(fp16 ? "add_fp16" : "add");
    engine.useComputeShader(shader.shader);
    engine.bindShaderBuffer(resourceA->shaderBufferId, 0);
    engine.bindShaderBuffer(resourceB->shaderBufferId, 1);
    engine.bindShaderBuffer(resourceC->shaderBufferId, 2);

    engine.setComputeUniform(shader.shader, "count", static_cast<int>(a.numel()));
    engine.setComputeUniform(shader.shader, "alpha", static_cast<float>(alpha.toDouble()));

    const int64_t invocations = fp16 ? (a.numel() + 1) / 2 : a.numel();
    engine.dispatchComputeShader(static_cast<unsigned int>((invocations + 255) / 256), 1, 1);
    
    return output;
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("add.Tensor", TORCH_FN(custom_add));
}