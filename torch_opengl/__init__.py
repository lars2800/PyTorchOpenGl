import os
import sys
import torch

_engine_initialized = False

def is_available():
    return _engine_initialized

def device_count():
    return 1 if is_available() else 0

def current_device():
    return 0

def init():
    global _engine_initialized
    torch.ops.torch_opengl.init_engine()
    _engine_initialized = True


# Load the compiled C++ library.
extension = ".pyd" if os.name == "nt" else ".so"
library_path = os.path.join(
    os.path.dirname(__file__),
    "_C" + extension
)

torch.ops.load_library(library_path)

# Rename PrivateUse1.
torch.utils.rename_privateuse1_backend("torch_opengl")

# Register the Python device module.
torch._register_device_module(
    "torch_opengl",
    sys.modules[__name__]
)

# Generate convenience methods.
torch.utils.generate_methods_for_privateuse1_backend()

# Initialize the engine.
init()