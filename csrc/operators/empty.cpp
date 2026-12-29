#pragma once

#include <ATen/ATen.h>
#include <ATen/EmptyTensor.h>
#include <torch/library.h>

#include <optional>

at::Tensor custom_empty_memory_format(
    c10::IntArrayRef size,
    std::optional<c10::ScalarType> dtype,
    std::optional<c10::Layout> layout,
    std::optional<c10::Device> device,
    std::optional<bool> pin_memory,
    std::optional<c10::MemoryFormat> memory_format
) {

    // Resolve default options.
    auto scalar_type = dtype.value_or(at::kFloat);

    auto tensor_layout = layout.value_or(at::kStrided);

    auto tensor_device = device.value_or(
        c10::Device(c10::DeviceType::PrivateUse1, 0)
    );

    auto tensor_memory_format = memory_format.value_or(
        c10::MemoryFormat::Contiguous
    );

    // Validate options.
    TORCH_CHECK(
        tensor_layout == at::kStrided,
        "OpenGL backend only supports strided tensors"
    );

    TORCH_CHECK(
        tensor_device.type() == c10::DeviceType::PrivateUse1,
        "Expected PrivateUse1 device"
    );

    TORCH_CHECK(
        !pin_memory.value_or(false),
        "Pinned memory is not supported by OpenGL backend"
    );

    // Create the dispatch key set for our custom backend.
    constexpr c10::DispatchKeySet dispatch_keys(
        c10::DispatchKey::PrivateUse1
    );

    // Create tensor using the registered PrivateUse1 allocator.
    return at::detail::empty_generic(
        size,
        c10::GetAllocator(c10::DeviceType::PrivateUse1),
        dispatch_keys,
        scalar_type,
        tensor_memory_format
    );
}

// Register implementation.
TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl(
        "empty.memory_format",
        TORCH_FN(custom_empty_memory_format)
    );
}
