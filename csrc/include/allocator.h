#pragma once

#include <ATen/ATen.h>
#include <c10/core/Allocator.h>
#include <c10/core/Device.h>

#include <glad/gl.h>

struct GpuResource {
    GLuint shaderBufferId = 0;
    size_t nbytes = 0;
    c10::DataPtr hostBacking;
};

GpuResource* allocateGpuResource(size_t nbytes);
void freeGpuResource(void* gpuResourcePtr);

GpuResource* getGpuResource(const at::Tensor& tensor);

class CustomAllocator final : public c10::Allocator {
public:
    c10::DataPtr allocate(size_t nbytes) override;

    c10::DeleterFnPtr raw_deleter() const override;

    void copy_data(
        void* dest,
        const void* src,
        std::size_t count
    ) const override;
};