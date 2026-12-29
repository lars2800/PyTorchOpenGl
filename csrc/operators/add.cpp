#pragma once

#include <ATen/ATen.h>
#include <torch/library.h>

#include <iostream>

at::Tensor custom_add( const at::Tensor& a, const at::Tensor& b, const at::Scalar& alpha ) {
    std::cout << "custom_backend: tensors adding..." << std::endl;

    // Temporary stub:
    // Return the first tensor just to demonstrate dispatch.
    // We will implement actual addition later.

    return a;
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("add.Tensor", TORCH_FN(custom_add));
}