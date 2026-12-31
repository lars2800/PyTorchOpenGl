import torch
import torch_opengl

a = torch.rand(8, device="cpu").to(torch.float8_e4m3fn)
b = torch.rand(8, device="cpu").to(torch.float8_e4m3fn)

a = a.to("torch_opengl")
b = b.to("torch_opengl")

c = a + b

a = a.to("cpu")
b = b.to("cpu")
c = c.to("cpu")

print(f"Test Result:\na = {a}\nb = {b}\na + b = {c}")
