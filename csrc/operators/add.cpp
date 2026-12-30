#pragma once

#include <ATen/ATen.h>
#include <torch/library.h>

#include "allocator.h"
#include "engine.h"

at::Tensor custom_add(
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Scalar& alpha
) {
    GpuResource* resourceA = getGpuResource(a);
    GpuResource* resourceB = getGpuResource(b);

    return a;
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("add.Tensor", TORCH_FN(custom_add));
}