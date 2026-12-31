#pragma once

#include "include/allocator.h"
#include "include/engine.h"

#include <c10/core/CPUAllocator.h>
#include <cstring>
#include <memory>

//
// GpuResource
//

GpuResource* allocateGpuResource(size_t nbytes) {
    OpenGlEngine& engine = OpenGlEngine::get();

    auto* resource = new GpuResource{};

    try {
        resource->shaderBufferId = engine.createShaderBuffer(nbytes);
        return resource;
    }
    catch (...) {
        engine.deleteShaderBuffer(resource->shaderBufferId);
        delete resource;
        throw;
    }
}

void freeGpuResource(void* ptr) {
    if (!ptr) return;

    auto* resource = static_cast<GpuResource*>(ptr);
    OpenGlEngine::get().deleteShaderBuffer(resource->shaderBufferId);

    delete resource;
}

GpuResource* getGpuResource(const at::Tensor& tensor) {
    auto& dataPtr = tensor.storage().data_ptr();

    return static_cast<GpuResource*>(dataPtr.get_context());
}

//
// Custom allocater
//

c10::DataPtr CustomAllocator::allocate(size_t nbytes) {
    auto device = c10::Device(c10::DeviceType::PrivateUse1, 0);

    if (nbytes == 0) {
        return c10::DataPtr(nullptr, device);
    }

    auto resource = std::make_unique<GpuResource>();

    resource->nbytes = nbytes;
    resource->hostBacking = c10::GetCPUAllocator()->allocate(nbytes);
    
    // Packed half operations access complete 32-bit words.
    const size_t gpuBytes = (nbytes + 3) & ~size_t(3);
    resource->shaderBufferId = OpenGlEngine::get().createShaderBuffer(gpuBytes);

    auto* context = resource.release();

    return c10::DataPtr(
        context->hostBacking.get(),
        context,
        &freeGpuResource,
        device
    );
}

c10::DeleterFnPtr CustomAllocator::raw_deleter() const {
    return nullptr;
}

void CustomAllocator::copy_data(void* dest, const void* src, size_t count) const {
    TORCH_CHECK(
        false,
        "OpenGL allocator copy_data is unsupported. "
        "Use a tensor copy operation."
    );
}
//
// Registration
//

static CustomAllocator custom_allocator;

REGISTER_ALLOCATOR(
    c10::DeviceType::PrivateUse1,
    &custom_allocator
);
