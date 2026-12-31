#include <ATen/ATen.h>
#include <torch/library.h>

at::Tensor custom_index_select(
    const at::Tensor& self,
    int64_t dim,
    const at::Tensor& index
) {
    TORCH_CHECK(self.is_contiguous(), "index_select: contiguous input required");
    TORCH_CHECK(index.is_contiguous(), "index_select: contiguous index required");

    auto self_cpu = self.to(at::kCPU);

    auto index_cpu = index.device().is_cpu() ? index : index.to(at::kCPU);

    auto result_cpu = at::index_select(self_cpu, dim, index_cpu);

    return result_cpu.to(self.device());
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("index_select", TORCH_FN(custom_index_select));
}