"""Tests encode_tiles and the top-k selection against a dense top-k."""

import pytest
import torch

from fsae.kernels import encode_tiles
from fsae.selection import TILE_LATENTS, dense_topk, select, tile_keep

pytestmark = pytest.mark.gpu

# Each shape is (tokens, d_in, d_sae, k).
SHAPES = {
    "training": (4096, 640, 16_384, 32),
    "width1024": (512, 1024, 32_768, 32),
    "k64": (256, 2048, 32_768, 64),
    "ragged": (333, 257, 3000, 16),
    "one-token": (1, 640, 4096, 32),
}

# The kernels add the products in a different order than cuBLAS, so a value can differ by this much.
TOLERANCE = 1e-4


def inputs(tokens, width, latents, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, width, device="cuda", generator=generator)
    weights = torch.randn(width, latents, device="cuda", generator=generator) / width**0.5
    bias = torch.randn(latents, device="cuda", generator=generator) * 0.1
    return x, weights, bias


def norms(latents, seed=0):
    """Returns per-latent scales between 0.5 and 1.5, like decoder row norms."""
    generator = torch.Generator(device="cuda").manual_seed(seed + 100)
    return 0.5 + torch.rand(latents, device="cuda", generator=generator)


def check_selection(selection, x, weights, bias, k, scales=None, dead=None):
    """
    Checks that the selection holds the k largest pre-activations of every token, or the k largest
    among the latents in `dead` if it is given.
    """
    dense = x @ weights + bias
    if scales is not None:
        dense = dense * scales
    if dead is None:
        expected, _ = dense_topk(x, weights, bias, k, scales)
    else:
        expected = dense.masked_fill(~dead, float("-inf")).topk(k, dim=-1).values
        assert dead[selection.indices].all()
    assert selection.indices.shape == (x.shape[0], k)
    # The selected values are the pre-activations of the selected latents.
    torch.testing.assert_close(
        selection.values, dense.gather(-1, selection.indices), atol=TOLERANCE, rtol=TOLERANCE
    )
    # They are the k largest. We sort both, so the order of ties does not matter.
    torch.testing.assert_close(
        selection.values.sort(dim=-1).values, expected.sort(dim=-1).values, atol=TOLERANCE, rtol=TOLERANCE
    )
    for row in range(min(x.shape[0], 64)):
        assert selection.indices[row].unique().numel() == k


@pytest.mark.parametrize("sizes", SHAPES.values(), ids=SHAPES.keys())
def test_selection_matches_topk(sizes):
    tokens, width, latents, k = sizes
    x, weights, bias = inputs(tokens, width, latents)
    check_selection(select(x, weights, bias, k), x, weights, bias, k)


def test_selection_with_decoder_norms():
    tokens, width, latents, k = SHAPES["width1024"]
    x, weights, bias = inputs(tokens, width, latents)
    scales = norms(latents)
    check_selection(select(x, weights, bias, k, scales), x, weights, bias, k, scales)


def dead_mask(latents, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed + 200)
    return torch.rand(latents, device="cuda", generator=generator) < 0.3


@pytest.mark.parametrize("sizes", SHAPES.values(), ids=SHAPES.keys())
def test_tiles_match_dense_product(sizes):
    # The outputs contain the `keep` largest pre-activations of each tile, largest first. The AuxK
    # outputs contain the largest among the dead latents of each tile.
    tokens, width, latents, k = sizes
    x, weights, bias = inputs(tokens, width, latents)
    scales, dead = norms(latents), dead_mask(latents)
    keep, auxiliary_keep = 5, 9
    values, indices, auxiliary_values, auxiliary_indices = encode_tiles(
        x, weights, bias, scales, keep, dead, auxiliary_keep
    )
    tiles = -(-latents // TILE_LATENTS)
    padding = tiles * TILE_LATENTS - latents
    dense = (x @ weights + bias) * scales
    for kept, kept_latents, scores, count in (
        (values, indices, dense, keep),
        (auxiliary_values, auxiliary_indices, dense.masked_fill(~dead, float("-inf")), auxiliary_keep),
    ):
        padded = torch.nn.functional.pad(scores, (0, padding), value=float("-inf"))
        padded = padded.view(tokens, tiles, TILE_LATENTS)
        expected = padded.topk(count, dim=-1).values
        kept = kept.view(tokens, tiles, count)
        torch.testing.assert_close(kept, expected, atol=TOLERANCE, rtol=TOLERANCE)
        # Each finite value is the pre-activation of its latent, which lies in its tile.
        finite = kept > float("-inf")
        kept_latents = kept_latents.view(tokens, tiles, count).long()
        rows = torch.arange(tokens, device="cuda")[:, None, None].expand_as(kept_latents)
        torch.testing.assert_close(
            kept[finite], scores[rows[finite], kept_latents[finite]], atol=TOLERANCE, rtol=TOLERANCE
        )
        tile_numbers = torch.arange(tiles, device="cuda")[None, :, None].expand_as(kept_latents)
        assert torch.equal(kept_latents[finite] // TILE_LATENTS, tile_numbers[finite])


def test_crowded_tile_falls_back():
    # With a large bias on the first k latents, the top k of every token are in the first tile. This
    # tile keeps fewer than k values, so every token falls back.
    tokens, width, latents, k = SHAPES["width1024"]
    x, weights, bias = inputs(tokens, width, latents)
    bias[:k] += 100.0
    selection = select(x, weights, bias, k)
    assert selection.fallback == tokens
    check_selection(selection, x, weights, bias, k)


@pytest.mark.parametrize("sizes", SHAPES.values(), ids=SHAPES.keys())
def test_tile_selection_rarely_falls_back(sizes):
    tokens, width, latents, k = sizes
    x, weights, bias = inputs(tokens, width, latents)
    scales, dead = norms(latents), dead_mask(latents)
    selection = select(x, weights, bias, k, scales, dead, width // 2)
    check_selection(selection, x, weights, bias, k, scales)
    check_selection(selection.auxiliary, x, weights, bias, width // 2, scales, dead)
    assert selection.fallback <= max(1, tokens // 100)
    assert selection.auxiliary.fallback <= max(1, tokens // 100)


def test_tile_keep():
    # With a mean of one selection per tile, the probability of 7 or more is 8.3e-5, below TILE_MISS.
    # The probability of 6 or more is 5.9e-4, above it.
    assert tile_keep(1.0, 1) == 7
    assert tile_keep(0.0, 100) == 1
    # More tiles need a larger keep for the same rate.
    assert tile_keep(0.25, 256) >= tile_keep(0.25, 16)
