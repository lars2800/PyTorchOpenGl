import pytest
import torch
import torch_opengl

@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("size", [0, 1, 3, 8, 513])
def test_add(dtype, size):
    
    # Generate input tensors
    a = torch.rand(size, dtype=dtype)
    b = torch.rand(size, dtype=dtype)

    # Compute expected result using PyTorch CPU
    expected = torch.add(a, b, alpha=0.5)

    # Compute actual result using torch_opengl
    actual = torch.add(
        a.to("torch_opengl"),
        b.to("torch_opengl"),
        alpha=0.5,
    ).cpu()

    # Compare results
    torch.testing.assert_close(actual, expected)
