import os
import sys
import torch

# Load the compiled C++ library.
extension = ".pyd" if os.name == "nt" else ".so"
library_path = os.path.join(os.path.dirname(__file__),"_C" + extension)
torch.ops.load_library(library_path)

# Give PrivateUse1 our backend's name.
torch.utils.rename_privateuse1_backend("torch_opengl")

# Register this Python package as torch.torch_opengl.
torch._register_device_module("torch_opengl", sys.modules[__name__] )

# Generate convenience methods such as Tensor.torch_opengl().
torch.utils.generate_methods_for_privateuse1_backend()

# init the engine
torch.ops.torch_opengl.init_engine()
