"""Tests sparse_decode against the float64 reference."""

import pytest
import torch

from fsae.kernels import sparse_decode
from support import check_within_bound, decode_inputs, decode_reference

pytestmark = pytest.mark.gpu

# Each shape is (tokens, selected latents per token, d_in, d_sae).
SHAPES = {
    "training": (4096, 64, 640, 16_384),
    # The AuxK loss selects d_in / 2 = 320 latents per token.
    "auxk": (4096, 320, 640, 16_384),
    "wide": (37, 320, 640, 65_536),
    "smallest": (1, 1, 640, 16_384),
    "unaligned": (3, 17, 641, 1_000),
    # The kernel picks its slice width from the number of latents and the L2 size.
    "4k-latents": (64, 64, 640, 4_096),
    "d1": (5, 64, 1, 10),
    "k0": (7, 0, 640, 100),
    "b0": (0, 64, 640, 100),
}


@pytest.mark.parametrize("index_dtype", [torch.int64, torch.int32], ids=["int64", "int32"])
@pytest.mark.parametrize("sizes", SHAPES.values(), ids=SHAPES.keys())
def test_matches_reference(sizes, index_dtype):
    indices, values, weights = decode_inputs(*sizes, index_dtype=index_dtype)
    output = sparse_decode(indices, values, weights)
    check_within_bound(output, decode_reference(indices, values, weights), str(sizes))


def test_misaligned_weights():
    # Weights that start 4 bytes into their storage need scalar loads in place of float4 loads.
    indices, values, weights = decode_inputs(64, 32, 640, 100)
    weights = torch.cat([weights.new_zeros(1), weights.flatten()])[1:].view(weights.shape)
    assert weights.is_contiguous() and weights.data_ptr() % 16 != 0
    check_within_bound(
        sparse_decode(indices, values, weights), decode_reference(indices, values, weights), ""
    )


def test_repeated_indices_are_summed():
    indices, values, weights = decode_inputs(64, 32, 640, 50)
    indices[:, 16:] = indices[:, :16]
    check_within_bound(
        sparse_decode(indices, values, weights), decode_reference(indices, values, weights), ""
    )


def test_deterministic():
    indices, values, weights = decode_inputs(*SHAPES["training"])
    assert torch.equal(sparse_decode(indices, values, weights), sparse_decode(indices, values, weights))


BAD_INPUTS = {
    "cpu-tensors": lambda i, v, w: (i.cpu(), v.cpu(), w.cpu()),
    "float64-weights": lambda i, v, w: (i, v, w.double()),
    "float16-values": lambda i, v, w: (i, v.half(), w),
    "float-indices": lambda i, v, w: (i.float(), v, w),
    "non-contiguous-values": lambda i, v, w: (i, torch.randn(16, 8, device="cuda").t(), w),
    "non-contiguous-weights": lambda i, v, w: (i, v, torch.randn(640, 100, device="cuda").t()),
    "shape-mismatch": lambda i, v, w: (i, v[:, :8].contiguous(), w),
    "1d-indices": lambda i, v, w: (i.flatten(), v.flatten(), w),
}


@pytest.mark.parametrize("case", BAD_INPUTS)
def test_rejects_bad_inputs(case):
    with pytest.raises(RuntimeError):
        sparse_decode(*BAD_INPUTS[case](*decode_inputs(8, 16, 640, 100)))
