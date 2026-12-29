import torch
import torch_opengl

a = torch.empty(5, device="torch_opengl")
b = torch.empty(5, device="torch_opengl")
c = a + b
