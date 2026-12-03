"""
Fake implementations of the operators, which torch.compile uses to trace them.
"""

import torch

# kTileColumns in csrc/encoder.cu
TILE_LATENTS = 128


def fake_decode(indices, values, weights):
    return weights.new_empty(indices.shape[0], weights.shape[1])


def fake_encode_tiles(inputs, weights, bias, scales, keep, dead, auxiliary_keep):
    tokens = inputs.shape[0]
    tiles = (weights.shape[1] + TILE_LATENTS - 1) // TILE_LATENTS
    slots = auxiliary_keep if dead.numel() > 0 else 0
    return [
        inputs.new_empty(tokens, tiles * keep),
        inputs.new_empty(tokens, tiles * keep, dtype=torch.int32),
        inputs.new_empty(tokens, tiles * slots),
        inputs.new_empty(tokens, tiles * slots, dtype=torch.int32),
    ]


def fake_sort_by_latent(indices, rows):
    return [
        indices.new_empty(indices.numel(), dtype=torch.int32),
        indices.new_empty(rows + 1, dtype=torch.int32),
    ]


def fake_decode_backward(indices, values, gradient, weights, positions, starts):
    return [torch.empty_like(values), torch.empty_like(weights)]


def fake_encode_backward(indices, gradient, inputs, rows, positions, starts):
    return [inputs.new_empty(rows, inputs.shape[1]), inputs.new_empty(rows)]


FAKES = {
    "sparse_decode": fake_decode,
    "encode_tiles": fake_encode_tiles,
    "sort_by_latent": fake_sort_by_latent,
    "decode_backward": fake_decode_backward,
    "encode_backward": fake_encode_backward,
}


def register_fakes(qualified_name) -> None:
    """`qualified_name` maps "sparse_decode" to a full name such as "fused_sae::sparse_decode"."""
    for name, fake in FAKES.items():
        torch.library.register_fake(qualified_name(name))(fake)
