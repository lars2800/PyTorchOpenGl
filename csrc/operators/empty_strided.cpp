#pragma once

#include <ATen/ATen.h>
#include <ATen/EmptyTensor.h>
#include <torch/library.h>

#include <optional>

at::Tensor custom_empty_strided(
    c10::IntArrayRef size,
    c10::IntArrayRef stride,
    std::optional<c10::ScalarType> dtype,
    std::optional<c10::Layout> layout,
    std::optional<c10::Device> device,
    std::optional<bool> pin_memory
) {

    auto scalar_type = dtype.value_or(at::kFloat);
    auto tensor_layout = layout.value_or(at::kStrided);
    auto tensor_device = device.value_or(c10::Device(c10::DeviceType::PrivateUse1, 0) );

    TORCH_CHECK(tensor_layout == at::kStrided,"OpenGL backend only supports strided tensors");
    TORCH_CHECK(tensor_device.type() == c10::DeviceType::PrivateUse1,"Expected PrivateUse1 device")
    TORCH_CHECK(!pin_memory.value_or(false),"Pinned memory is not supported");

    constexpr c10::DispatchKeySet dispatch_keys(c10::DispatchKey::PrivateUse1);

    return at::detail::empty_strided_generic(
        size,
        stride,
        c10::GetAllocator(c10::DeviceType::PrivateUse1),
        dispatch_keys,
        scalar_type
    );
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl(
        "empty_strided",
        TORCH_FN(custom_empty_strided)
    );
}
