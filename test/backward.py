"""
Tests sort_by_latent and the fused backward kernels against float64 references.

A value gradient is a dot product over the width, so its bound uses the width. A weight gradient row
has one term for each selection of its latent, so its bound uses the number of these selections.
"""

import pytest
import torch

from fsae.kernels import decode_backward, encode_backward, sort_by_latent
from support import FLOAT32_UNIT_ROUNDOFF, Reference, check_within_bound

pytestmark = pytest.mark.gpu

# Each shape is (tokens, selected latents per token, d_in, d_sae).
SHAPES = {
    "training": (4096, 32, 1024, 32_768),
    "k64": (1024, 64, 2048, 32_768),
    # The AuxK loss selects d_in / 2 = 320 latents per token.
    "auxk": (1024, 320, 640, 16_384),
    "widest": (64, 16, 4096, 1_000),
    "unaligned": (3, 17, 641, 1_000),
    "narrow": (5, 7, 13, 10),
    "smallest": (1, 1, 1, 1),
    "k0": (7, 0, 640, 100),
    "b0": (0, 17, 640, 100),
}


def inputs(tokens, selected, width, rows, seed=0, skew=False):
    """
    Returns indices, values, gradient, weights and inputs for one shape.

    With `skew`, half of all selections go to latent 0, which gives one very long run. The kernels do
    not require a token's latents to differ, so a token then selects latent 0 many times.
    """
    generator = torch.Generator(device="cuda").manual_seed(seed)
    indices = torch.randint(0, rows, (tokens, selected), device="cuda", generator=generator)
    if skew:
        indices[:, : selected // 2] = 0
    if tokens > 0 and selected > 0:
        indices[0, -1] = rows - 1
    values = torch.randn(tokens, selected, device="cuda", generator=generator).relu()
    gradient = torch.randn(tokens, width, device="cuda", generator=generator)
    weights = torch.randn(rows, width, device="cuda", generator=generator)
    activations = torch.randn(tokens, width, device="cuda", generator=generator)
    return indices, values, gradient, weights, activations


def row_sums(indices, values, matrix, rows) -> Reference:
    """Returns the float64 sums of values[t, j] * matrix[t] into row indices[t, j], with the error bound."""
    width = matrix.shape[1]
    value = torch.zeros(rows, width, device="cuda", dtype=torch.float64)
    magnitude = torch.zeros_like(value)
    for start in range(0, indices.shape[0], 256):
        block = slice(start, start + 256)
        products = values[block].double().unsqueeze(-1) * matrix[block].double().unsqueeze(1)
        flat = indices[block].flatten()
        value.index_add_(0, flat, products.flatten(0, 1))
        magnitude.index_add_(0, flat, products.abs().flatten(0, 1))
    counts = torch.bincount(indices.flatten(), minlength=rows).double().unsqueeze(-1)
    return Reference(value, (counts + 1) * FLOAT32_UNIT_ROUNDOFF * magnitude)


def dots(gradient, weights, indices) -> Reference:
    """Computes gradient[t] . weights[indices[t, j]] in float64, with its error bound."""
    value = torch.empty(indices.shape, device="cuda", dtype=torch.float64)
    magnitude = torch.empty_like(value)
    for start in range(0, indices.shape[0], 256):
        block = slice(start, start + 256)
        products = gradient[block].double().unsqueeze(1) * weights[indices[block]].double()
        value[block] = products.sum(-1)
        magnitude[block] = products.abs().sum(-1)
    return Reference(value, (gradient.shape[1] + 1) * FLOAT32_UNIT_ROUNDOFF * magnitude)


@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
@pytest.mark.parametrize("sizes", SHAPES.values(), ids=SHAPES.keys())
def test_sort_by_latent(sizes, skew):
    rows = sizes[3]
    indices = inputs(*sizes, skew=skew)[0]
    positions, starts = sort_by_latent(indices, rows)
    assert starts.shape == (rows + 1,)
    assert positions.shape == (indices.numel(),)
    flat = indices.flatten()
    counts = torch.bincount(flat, minlength=rows)
    expected = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    assert torch.equal(starts.long(), expected)
    if positions.numel():
        assert torch.equal(positions.long().sort().values, torch.arange(flat.numel(), device="cuda"))
        assert torch.all(flat[positions.long()].diff() >= 0)


@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
@pytest.mark.parametrize("index_dtype", [torch.int64, torch.int32], ids=["int64", "int32"])
@pytest.mark.parametrize("sizes", SHAPES.values(), ids=SHAPES.keys())
def test_decode_backward(sizes, index_dtype, skew):
    rows = sizes[3]
    indices, values, gradient, weights, _ = inputs(*sizes, skew=skew)
    indices = indices.to(index_dtype)
    order = sort_by_latent(indices, rows)
    values_gradient, weights_gradient = decode_backward(indices, values, gradient, weights, order)
    long = indices.long()
    check_within_bound(values_gradient, dots(gradient, weights, long), "values gradient")
    check_within_bound(weights_gradient, row_sums(long, values, gradient, rows), "weights gradient")


@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
@pytest.mark.parametrize("index_dtype", [torch.int64, torch.int32], ids=["int64", "int32"])
@pytest.mark.parametrize("sizes", SHAPES.values(), ids=SHAPES.keys())
def test_encode_backward(sizes, index_dtype, skew):
    rows = sizes[3]
    indices, gradient_values, _, _, activations = inputs(*sizes, skew=skew)
    # The gradient of the pre-activations takes both signs.
    gradient_values = gradient_values - 0.5
    indices = indices.to(index_dtype)
    order = sort_by_latent(indices, rows)
    weights_gradient, bias_gradient = encode_backward(indices, gradient_values, activations, rows, order)
    long = indices.long()
    weights = row_sums(long, gradient_values, activations, rows)
    check_within_bound(weights_gradient, weights, "weights gradient")
    bias = row_sums(long, gradient_values, torch.ones(sizes[0], 1, device="cuda"), rows)
    bias = Reference(bias.value.squeeze(-1), bias.bound.squeeze(-1))
    check_within_bound(bias_gradient, bias, "bias gradient")


def test_decode_backward_is_deterministic():
    sizes = SHAPES["auxk"]
    indices, values, gradient, weights, _ = inputs(*sizes, skew=True)
    order = sort_by_latent(indices, sizes[3])
    first = decode_backward(indices, values, gradient, weights, order)
    second = decode_backward(indices, values, gradient, weights, order)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
