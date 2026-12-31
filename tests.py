import torch
import torch_opengl

a = torch.rand(5, device="torch_opengl")
b = torch.rand(5, device="torch_opengl")
c = a + b

#print(f"A:\n{a}\n\nB:\n{b}\n\nA + B =\n{c}")
