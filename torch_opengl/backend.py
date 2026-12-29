import torch

def register_backend():
    torch.utils.rename_privateuse1_backend("torch_opengl")
    torch.utils.generate_methods_for_privateuse1_backend()
