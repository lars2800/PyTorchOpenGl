import os
import torch

extension = ".pyd" if os.name == "nt" else ".so"

library_path = os.path.join(
    os.path.dirname(__file__),
    "_C" + extension
)

torch.ops.load_library(library_path)

torch.utils.rename_privateuse1_backend(
    "custom_backend"
)

torch.utils.generate_methods_for_privateuse1_backend()