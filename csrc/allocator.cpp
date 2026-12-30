#pragma once

#include "allocator.h"
#include "engine.h"

#include <cstring>

//
// GpuResource
//

GpuResource* allocateGpuResource(size_t nbytes) {
    OpenGlEngine& engine = OpenGlEngine::get();

    auto* resource = new GpuResource{};

    try {
        resource->shaderBufferId = engine.createShaderBuffer(nbytes);
        resource->mappedPtr = engine.mapShaderBuffer(
            resource->shaderBufferId
        );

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

    OpenGlEngine& engine = OpenGlEngine::get();
    auto* resource = static_cast<GpuResource*>(ptr);

    if (resource->mappedPtr)
        engine.unmapShaderBuffer(resource->shaderBufferId);

    engine.deleteShaderBuffer(resource->shaderBufferId);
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
    GpuResource* resource = allocateGpuResource(nbytes);

    return c10::DataPtr(
        resource->mappedPtr,
        resource,
        &freeGpuResource,
        c10::Device(c10::DeviceType::PrivateUse1, 0)
    );
}

c10::DeleterFnPtr CustomAllocator::raw_deleter() const {
    return nullptr;
}

void CustomAllocator::copy_data( void* dest, const void* src, std::size_t count) const {
    std::memcpy(dest, src, count);
}

//
// Registration
//

static CustomAllocator custom_allocator;

REGISTER_ALLOCATOR(
    c10::DeviceType::PrivateUse1,
    &custom_allocator
);