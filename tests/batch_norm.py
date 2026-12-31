import torch
import torch_opengl

x = torch.randn(2, 64, 32, 32).to("torch_opengl")
weight = torch.randn(64).to("torch_opengl")
bias = torch.randn(64).to("torch_opengl")
mean = torch.randn(64).to("torch_opengl")
var = torch.rand(64).to("torch_opengl")

expected, _, _ = torch.native_batch_norm(
    x, weight, bias, mean, var, False, 0.1, 1e-5
)

expected = expected.to("cpu")
