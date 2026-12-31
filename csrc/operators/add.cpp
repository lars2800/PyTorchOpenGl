#pragma once

#include <ATen/ATen.h>
#include <torch/library.h>

#include "include/allocator.h"
#include "include/engine.h"
#include "include/shader.h"

at::Tensor custom_add(const at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha) {
    OpenGlEngine& engine = OpenGlEngine::get();
    ShaderManager& shaderManager = ShaderManager::get();

    TORCH_CHECK(a.is_contiguous(), "a must be contiguous");
    TORCH_CHECK(b.is_contiguous(), "b must be contiguous")
    TORCH_CHECK(a.sizes() == b.sizes(),"Tensor shapes must match");

    bool fp32 = a.scalar_type() == at::kFloat;
    bool fp8 = a.scalar_type() == at::ScalarType::Float8_e4m3fn;
    TORCH_CHECK(fp32 || fp8, "Unsupported dtype");

    auto output = at::empty_like(a);

    auto* resourceA = getGpuResource(a);
    auto* resourceB = getGpuResource(b);
    auto* resourceC = getGpuResource(output);

    ComputeShader& shader = shaderManager.getShader(fp8 ? "add_fp8" : "add");
    engine.useComputeShader(shader.shader);

    engine.bindShaderBuffer(resourceA->shaderBufferId, 0);
    engine.bindShaderBuffer(resourceB->shaderBufferId, 1);
    engine.bindShaderBuffer(resourceC->shaderBufferId, 2);

    int countU = static_cast<int>(a.numel());
    engine.setComputeUniform( shader.shader, "count", countU );

    float alphaU = static_cast<float>(alpha.toDouble());
    engine.setComputeUniform( shader.shader, "alpha", alphaU );

    if ( fp8 ){
        // Fp8 packs 4 values into 1 uint32
        int64_t count = a.numel();
        int64_t words = (count + 3) / 4;

        if (words > 0) {
            engine.dispatchComputeShader(static_cast<unsigned int>((words + 255) / 256),1, 1);
        }
    }
    else{
        // Fp32
        engine.dispatchComputeShader( static_cast<unsigned int>( (countU + 255) / 256 ), 1, 1 );
    }

    return output;
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("add.Tensor", TORCH_FN(custom_add));
}