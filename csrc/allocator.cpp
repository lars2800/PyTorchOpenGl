#pragma once

#include <c10/core/Allocator.h>
#include <c10/core/Device.h>

#include "engine.h"

#include <glad/gl.h>
#include <GLFW/glfw3.h>

#include <cstddef>
#include <cstring>
#include <stdexcept>

//
// GPU resources
//

struct GpuResource {
    GLuint shaderBufferId = 0;
    void* mappedPtr = nullptr;
};

GpuResource* allocateGpuResource(size_t nbytes) {

    OpenGlEngine& openGlEngine = OpenGlEngine::get();
    auto* resource = new GpuResource{};

    try {

        // Allocate OpenGL buffer.
        resource->shaderBufferId = openGlEngine.createShaderBuffer(nbytes);

        // Map GPU buffer into CPU address space.
        glBindBuffer( GL_SHADER_STORAGE_BUFFER, resource->shaderBufferId );

        resource->mappedPtr = glMapBuffer( GL_SHADER_STORAGE_BUFFER, GL_READ_WRITE);

        if (resource->mappedPtr == nullptr) {
            throw std::runtime_error("OpenGL buffer mapping failed");
        }

        return resource;

    } catch (...) {

        if (resource->shaderBufferId != 0) {
            glDeleteBuffers(1, &resource->shaderBufferId);
        }

        delete resource;
        throw;
    }
}

void freeGpuResource(void* gpuResourcePtr) {

    if (gpuResourcePtr == nullptr) {
        return;
    }

    auto* resource  = static_cast<GpuResource*>(gpuResourcePtr);

    // Unmap buffer.
    glBindBuffer( GL_SHADER_STORAGE_BUFFER, resource->shaderBufferId );

    if (resource->mappedPtr != nullptr) { glUnmapBuffer(GL_SHADER_STORAGE_BUFFER); }

    // Delete OpenGL buffer.
    glDeleteBuffers(1, &resource->shaderBufferId);

    delete resource;
}

//
// Custom allocator
//

class CustomAllocator final : public c10::Allocator {
public:

    c10::DataPtr allocate(size_t nbytes) override {

        GpuResource* resource = allocateGpuResource(nbytes);

        return c10::DataPtr(
            resource->mappedPtr,
            resource,
            &freeGpuResource,
            c10::Device(c10::DeviceType::PrivateUse1, 0)
        );
    }

    c10::DeleterFnPtr raw_deleter() const override {
        return nullptr;
    }

    void copy_data( void* dest, const void* src, std::size_t count ) const override {
        std::memcpy(dest, src, count);
    }
};

//
// Registration
//

static CustomAllocator custom_allocator;

REGISTER_ALLOCATOR(
    c10::DeviceType::PrivateUse1,
    &custom_allocator
);
