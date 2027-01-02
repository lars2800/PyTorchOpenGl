import pytest
import torch
import torch_opengl

@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    "shape",
    [
        (2, 64, 32, 32),
        (1, 16, 8, 8),
        (4, 32, 16, 16),
        (2, 128, 8, 8),
    ],
)
def test_native_batch_norm(dtype, shape):
    # Number of channels
    channels = shape[1]

    # Generate CPU inputs
    x = torch.randn(shape, dtype=dtype)
    weight = torch.randn(channels, dtype=dtype)
    bias = torch.randn(channels, dtype=dtype)
    mean = torch.randn(channels, dtype=dtype)
    var = torch.rand(channels, dtype=dtype)

    # CPU reference implementation
    expected, _, _ = torch.native_batch_norm(
        x,
        weight,
        bias,
        mean,
        var,
        False,  # training
        0.1,    # momentum
        1e-5,   # eps
    )

    # torch_opengl implementation
    actual, _, _ = torch.native_batch_norm(
        x.to("torch_opengl"),
        weight.to("torch_opengl"),
        bias.to("torch_opengl"),
        mean.to("torch_opengl"),
        var.to("torch_opengl"),
        False,
        0.1,
        1e-5,
    )

    # Move result back to CPU
    actual = actual.cpu()

    # Compare results
    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-3 if dtype == torch.float16 else 1e-5,
        atol=1e-3 if dtype == torch.float16 else 1e-6,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(4, 3), (2, 5, 7), (3, 4, 5, 6)])
@pytest.mark.parametrize("track_stats,affine", [(True, True), (False, False)])
def test_native_batch_norm_training(dtype, shape, track_stats, affine):
    x = torch.randn(shape, dtype=dtype)
    channels = shape[1]
    weight = torch.randn(channels, dtype=dtype) if affine else None
    bias = torch.randn(channels, dtype=dtype) if affine else None
    mean = torch.randn(channels, dtype=dtype) if track_stats else None
    var = torch.rand(channels, dtype=dtype) if track_stats else None
    gl_mean = mean.to("torch_opengl") if track_stats else None
    gl_var = var.to("torch_opengl") if track_stats else None
    expected = torch.native_batch_norm(x, weight, bias, mean, var, True, 0.3, 1e-4)
    actual = torch.native_batch_norm(
        x.to("torch_opengl"),
        weight.to("torch_opengl") if affine else None,
        bias.to("torch_opengl") if affine else None,
        gl_mean, gl_var, True, 0.3, 1e-4,
    )
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result.cpu(), reference)
    if track_stats:
        torch.testing.assert_close(gl_mean.cpu(), mean)
        torch.testing.assert_close(gl_var.cpu(), var)
