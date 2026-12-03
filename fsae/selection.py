"""
Top-k selection from the per-tile candidates of the fused encoder.

The fused encoder keeps the `keep` largest pre-activations of each token in each tile of 128 latents.
The k largest candidates of a token are its k largest pre-activations unless one tile held more than
`keep` of them. Then the last kept value of that tile is at least the k-th largest candidate. So
from_tiles finds every such token and computes it again densely, which is the fallback. We choose
`keep` so that about TILE_MISS of the tokens fall back, if the top k of a token fall into the tiles
independently.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from fsae import kernels

# The fused encoder works on tiles of this many latents.
TILE_LATENTS = 128

# The share of tokens with more than `keep` of their top k in one tile. We model the number of the top
# k in one tile as a Poisson variable.
TILE_MISS = 1e-4


@dataclass
class Selection:
    """
    The k largest pre-activations of each token, and how many tokens we computed again densely.

    `values` holds the pre-activations with the bias and `indices` their latents, both (tokens, k).
    """

    values: torch.Tensor
    indices: torch.Tensor
    fallback: int
    # The AuxK selection among the dead latents, or None.
    auxiliary: "Selection | None" = None


def dense_topk(inputs, weights, bias, k, scales=None):
    """Returns the k largest entries of each row of (inputs @ weights + bias) * scales, and their latents."""
    preactivations = inputs @ weights + bias
    if scales is not None:
        preactivations = preactivations * scales
    return torch.topk(preactivations, k, dim=-1, sorted=False)


def dense_auxiliary(inputs, weights, bias, k, scales, dead):
    """Returns the k largest pre-activations of each token among the dead latents, and their latents."""
    latents = dead.nonzero().squeeze(-1)
    preactivations = inputs @ weights[:, latents] + bias[latents]
    if scales is not None:
        preactivations = preactivations * scales[latents]
    values, positions = preactivations.topk(k, dim=-1, sorted=False)
    return values, latents[positions]


def tile_keep(rate: float, tiles: int) -> int:
    """
    Returns the smallest `keep` for which the probability is below TILE_MISS that one of `tiles` tiles
    has `keep` or more selections. Each tile has a Poisson number of selections with mean `rate`.
    """
    keep = 1
    # tail is the probability that a Poisson variable with mean `rate` is at least `keep`.
    term = math.exp(-rate)
    tail = 1.0 - term
    while tiles * tail >= TILE_MISS and keep < TILE_LATENTS:
        term *= rate / keep
        tail -= term
        keep += 1
    return keep


def from_tiles(values, latents, k, keep, exact, dense) -> Selection:
    """
    Returns the top k of each token's per-tile candidates. `dense(rows)` computes the tokens in `rows`
    again, the ones for which some tile's last kept value is at least the token's k-th largest
    candidate. If `exact` is true, no tile dropped a value, and no token falls back.
    """
    top, positions = values.topk(k, dim=-1, sorted=False)
    indices = latents.gather(-1, positions).long()
    if exact:
        return Selection(top, indices, 0)
    smallest = top.min(dim=-1, keepdim=True).values
    last = values.view(values.shape[0], -1, keep)[:, :, -1]
    fallback = (last >= smallest).any(dim=-1).nonzero().squeeze(-1)
    if fallback.numel() > 0:
        top[fallback], indices[fallback] = dense(fallback)
    return Selection(top, indices, fallback.numel())


@torch.no_grad()
def select(inputs, weights, bias, k, scales=None, dead=None, auxiliary_k=0) -> Selection:
    """
    Returns the k largest pre-activations of each token and their latents.

    `weights` is sae_lens's W_enc. `scales` holds the decoder norms if sae_lens rescales by them. If
    `dead` is a bool mask of the dead latents, `auxiliary` contains the auxiliary_k largest
    pre-activations of each token among them.
    """
    latents = weights.shape[1]
    tiles = math.ceil(latents / TILE_LATENTS)
    keep = tile_keep(k / tiles, tiles)
    scales = torch.ones_like(bias) if scales is None else scales.contiguous()

    def main_dense(rows):
        return dense_topk(inputs[rows], weights, bias, k, scales)

    if dead is None or auxiliary_k == 0:
        values, indices = kernels.encode_tiles(inputs, weights, bias, scales, keep)
        return from_tiles(values, indices, k, keep, False, main_dense)
    dead = dead.bool().contiguous()
    per_tile = F.pad(dead.int(), (0, tiles * TILE_LATENTS - latents)).view(tiles, TILE_LATENTS).sum(dim=-1)
    largest, total = (int(value) for value in torch.stack([per_tile.max(), per_tile.sum()]).tolist())
    # The densest tile holds a share largest / total of the dead latents, and so of the AuxK selections.
    auxiliary_keep = min(largest, tile_keep(auxiliary_k * largest / total, tiles))
    values, indices, auxiliary_values, auxiliary_indices = kernels.encode_tiles(
        inputs, weights, bias, scales, keep, dead, auxiliary_keep
    )
    selection = from_tiles(values, indices, k, keep, False, main_dense)
    selection.auxiliary = from_tiles(
        auxiliary_values,
        auxiliary_indices,
        auxiliary_k,
        auxiliary_keep,
        auxiliary_keep == largest,
        lambda rows: dense_auxiliary(inputs[rows], weights, bias, auxiliary_k, scales, dead),
    )
    return selection
