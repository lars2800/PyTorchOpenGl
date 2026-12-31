import torch
import torch_opengl

for dtype in (torch.float16, torch.float32):
    for size in (0, 1, 3, 8, 513):
        a = torch.rand(size, dtype=dtype)
        b = torch.rand(size, dtype=dtype)
        expected = torch.add(a, b, alpha=0.5)
        actual = torch.add(a.to("torch_opengl"), b.to("torch_opengl"), alpha=0.5).cpu()
        torch.testing.assert_close(actual, expected)
        print(f"{dtype}, size={size}: passed")
