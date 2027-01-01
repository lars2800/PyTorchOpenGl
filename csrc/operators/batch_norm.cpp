#pragma once

#include <ATen/ATen.h>
#include <torch/library.h>

#include "include/allocator.h"
#include "include/engine.h"
#include "include/shader.h"

std::tuple<at::Tensor, at::Tensor, at::Tensor>
custom_native_batch_norm(
    const at::Tensor& input,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& running_mean,
    const std::optional<at::Tensor>& running_var,
    bool training,
    double momentum,
    double eps
) {
    TORCH_CHECK(!training, "Training is unsupported");
    TORCH_CHECK(input.dim() >= 2, "Expected at least 2 dimensions");
    TORCH_CHECK(input.is_contiguous(), "Expected contiguous input");
    TORCH_CHECK(running_mean.has_value() && running_var.has_value(),"Running statistics are required");

    const bool fp16 = input.scalar_type() == at::kHalf;
    TORCH_CHECK(input.scalar_type() == at::kFloat || fp16, "Only float32 and float16 are supported"); // Asuming evry tensor has the same dtype

    // pre calculations
    int64_t channels = input.size(1);
    int64_t spatial = 1;

    for (int64_t d = 2; d < input.dim(); ++d){
        spatial *= input.size(d);
    }
    
    auto output = at::empty_like(input);
    auto saved_mean = at::empty({0}, input.options());
    auto saved_invstd = at::empty({0}, input.options());

    if (input.numel() == 0){
        return {output, saved_mean, saved_invstd};
    }

    // 'actual' GPU compute
    auto& engine = OpenGlEngine::get();
    auto& shaderManager = ShaderManager::get();
    ComputeShader& shader = shaderManager.getShader(fp16 ? "batch_norm_fp16" : "batch_norm");

    engine.useComputeShader(shader.shader);

    engine.bindShaderBuffer(getGpuResource(input)->shaderBufferId, 0);
    engine.bindShaderBuffer(getGpuResource(*running_mean)->shaderBufferId, 1);
    engine.bindShaderBuffer(getGpuResource(*running_var)->shaderBufferId, 2);
    if (weight){ engine.bindShaderBuffer(getGpuResource(*weight)->shaderBufferId, 3); };
    if (bias){engine.bindShaderBuffer(getGpuResource(*bias)->shaderBufferId, 4); };
    engine.bindShaderBuffer(getGpuResource(output)->shaderBufferId, 5);

    engine.setComputeUniform(shader.shader, "count",static_cast<int>(input.numel()));
    engine.setComputeUniform(shader.shader, "channels",static_cast<int>(channels));
    engine.setComputeUniform(shader.shader, "spatial",static_cast<int>(spatial));
    engine.setComputeUniform(shader.shader, "eps",static_cast<float>(eps));
    engine.setComputeUniform(shader.shader, "hasWeight",weight.has_value());
    engine.setComputeUniform(shader.shader, "hasBias",bias.has_value());

    const int64_t invocations = fp16 ? (input.numel() + 1) / 2 : input.numel();
    engine.dispatchComputeShader(static_cast<unsigned int>((invocations + 255) / 256), 1, 1);

    return {output, saved_mean, saved_invstd};
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m){
    m.impl("native_batch_norm",
           TORCH_FN(custom_native_batch_norm));
}
