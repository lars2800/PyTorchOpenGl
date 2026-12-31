#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>

#include "include/allocator.h"
#include "include/engine.h"

using OpenGlDeviceGuard = c10::impl::NoOpDeviceGuardImpl<c10::DeviceType::PrivateUse1>;
C10_REGISTER_GUARD_IMPL(PrivateUse1, OpenGlDeviceGuard);

at::Tensor& custom_copy_(
    at::Tensor& dst,
    const at::Tensor& src,
    bool non_blocking
) {
    auto& engine = OpenGlEngine::get();

    const bool dst_gl = dst.device().type() == c10::DeviceType::PrivateUse1;
    const bool src_gl = src.device().type() == c10::DeviceType::PrivateUse1;

    TORCH_CHECK ( (dst_gl && src.device().is_cpu()) || (src_gl && dst.device().is_cpu()),"OpenGL copy_ currently supports copying between CPU and OpenGL only");
    TORCH_CHECK(dst.layout() == at::kStrided && src.layout() == at::kStrided, "copy_: expected strided tensors");
    TORCH_CHECK(dst.is_contiguous() && src.is_contiguous(), "copy_: expected contiguous tensors");
    TORCH_CHECK(dst.sizes() == src.sizes(), "copy_: broadcasting is not supported");
    TORCH_CHECK(dst.scalar_type() == src.scalar_type(),"copy_: dtype conversion is not supported");
    TORCH_CHECK(!dst.is_conj() && !src.is_conj() && !dst.is_neg() && !src.is_neg(),"copy_: conjugate and negative views are not supported");

    // Transfers are synchronous even when non_blocking is requested.
    (void)non_blocking;
    if (dst.numel() == 0) return dst;

    const size_t nbytes = static_cast<size_t>(dst.numel()) * dst.element_size();
    
    if (dst_gl) {
        // CPU -> OpenGl
        auto* resource = getGpuResource(dst);
        engine.uploadBuffer(
            resource->shaderBufferId,
            dst.storage_offset() * dst.element_size(),
            nbytes,
            src.data_ptr()
        );

    } else {
        // OpenGl -> CPU
        auto* resource = getGpuResource(src);
        engine.readBuffer(
            resource->shaderBufferId,
            src.storage_offset() * src.element_size(),
            nbytes,
            dst.data_ptr()
        );
    }
    
    return dst;
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("copy_", TORCH_FN(custom_copy_));
}
