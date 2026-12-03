"""
Float64 references with a bound on the rounding error, which the tests share.

A kernel sums n float32 products for each output element. In any order of the additions, the error
is at most (n + 1) * u * (sum of |product|). Here u = 2^-24 is the float32 unit roundoff. A missing or
wrong product gives an error far outside this bound.
"""

from dataclasses import dataclass

import torch

FLOAT32_UNIT_ROUNDOFF = 2.0**-24


@dataclass(frozen=True)
class Reference:
    """The exact result in float64, and the largest allowed error for each element."""

    value: torch.Tensor
    bound: torch.Tensor


class IncorrectOutput(AssertionError):
    pass


def check_within_bound(output: torch.Tensor, reference: Reference, label: str) -> None:
    """Raises IncorrectOutput, naming the first wrong element, if `output` lies outside the bound."""
    if output.dtype != torch.float32:
        raise IncorrectOutput(f"{label}: dtype {output.dtype}, expected torch.float32")
    if output.shape != reference.value.shape:
        expected = tuple(reference.value.shape)
        raise IncorrectOutput(f"{label}: shape {tuple(output.shape)}, expected {expected}")
    # A NaN compares false with any bound, so it would pass the comparison below.
    if not torch.isfinite(output).all():
        raise IncorrectOutput(f"{label}: output contains non-finite values")
    error = (output.double() - reference.value).abs()
    # The small constant changes the comparison only where every product is zero, so the bound is zero too.
    outside = error > reference.bound + 1e-30
    if outside.any():
        position = tuple(outside.nonzero()[0].tolist())
        raise IncorrectOutput(
            f"{label}: {int(outside.sum())} elements outside the float32 rounding bound. "
            f"The first is at {position}: got {output[position].item():.8g}, "
            f"expected {reference.value[position].item():.8g}, "
            f"error {error[position].item():.3g} > bound {reference.bound[position].item():.3g}."
        )


def decode_inputs(tokens, selected, width, latents, index_dtype=torch.int64, seed=0):
    """Returns random indices, non-negative values and weights for sparse_decode."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    indices = torch.randint(
        0, latents, (tokens, selected), device="cuda", generator=generator, dtype=index_dtype
    )
    if tokens > 0 and selected > 0:
        # Select the last and the first row, so that off-by-one addressing produces a wrong result.
        indices[0, 0] = latents - 1
        indices[-1, -1] = 0
    values = torch.randn(tokens, selected, device="cuda", generator=generator).relu()
    weights = torch.randn(latents, width, device="cuda", generator=generator)
    return indices, values, weights


def decode_reference(indices, values, weights, chunk=256) -> Reference:
    """Computes sparse_decode in float64, in chunks of `chunk` tokens, with its rounding-error bound."""
    weights = weights.double()
    tokens, selected = indices.shape
    value = torch.empty(tokens, weights.shape[1], device=weights.device, dtype=torch.float64)
    magnitude = torch.empty_like(value)
    for start in range(0, tokens, chunk):
        block = slice(start, start + chunk)
        products = values[block].double().unsqueeze(-1) * weights[indices[block].long()]
        value[block] = products.sum(1)
        magnitude[block] = products.abs().sum(1)
    return Reference(value, (selected + 1) * FLOAT32_UNIT_ROUNDOFF * magnitude)
