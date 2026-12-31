#include <ATen/ops/view_native.h>
#include <torch/library.h>

at::Tensor custom_view(
    const at::Tensor& self,
    c10::SymIntArrayRef size
) {
    return at::native::view_symint(self, size);
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("view", TORCH_FN(custom_view));
}