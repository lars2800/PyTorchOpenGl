#include <ATen/ATen.h>
#include <torch/library.h>

#include "include/allocator.h"
#include "include/engine.h"

at::Tensor& custom_uniform_(
    at::Tensor& self,
    double from,
    double to,
    std::optional<at::Generator> generator
) {
    OpenGlEngine& engine = OpenGlEngine::get();

    TORCH_CHECK(self.is_contiguous(), "Expected contiguous tensor");
    TORCH_CHECK(self.scalar_type() == at::kFloat, "Expected float32");

    // TODO: Gpu RNG
    auto cpu = at::empty(self.sizes(),at::TensorOptions().device(at::kCPU).dtype(at::kFloat));

    cpu.uniform_(from, to, generator);

    if (self.numel() > 0) {
        auto* resource = getGpuResource(self);
        engine.uploadBuffer(
            resource->shaderBufferId,
            self.storage_offset() * self.element_size(),
            self.numel() * self.element_size(),
            cpu.data_ptr<float>()
        );
    }

    return self;
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("uniform_", TORCH_FN(custom_uniform_));
}