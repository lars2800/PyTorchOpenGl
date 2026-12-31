import torch
import torch_opengl

a = torch.rand(5, device="torch_opengl")
b = torch.rand(5, device="torch_opengl")
c = a + b

a = a.to("cpu")
b = b.to("cpu")
c = c.to("cpu")

print(f"A:\n{a}\n\nB:\n{b}\n\nA + B =\n{c}")
torch.testing.assert_close(c, a + b)
