import torch

def register_backend():
    torch.utils.rename_privateuse1_backend("custom_backend")

    # Generate convenience methods such as:
    # tensor.custom_backend()
    # tensor.is_custom_backend
    torch.utils.generate_methods_for_privateuse1_backend()
