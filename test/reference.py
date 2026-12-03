"""Tests the float64 reference of sparse_decode and the rejection of wrong outputs, on the CPU."""

import pytest
import torch

from support import IncorrectOutput, check_within_bound, decode_reference

INDICES = torch.tensor([[2, 0], [1, 1]])
VALUES = torch.tensor([[1.0, 2.0], [0.5, 1.5]])
WEIGHTS = torch.tensor([[2.0, 1.0], [-1.0, 3.0], [0.0, -2.0]])


def test_reference_has_known_results():
    reference = decode_reference(INDICES, VALUES, WEIGHTS)
    expected = torch.tensor([[4.0, 0.0], [-2.0, 6.0]], dtype=torch.float64)
    assert torch.equal(reference.value, expected)
    check_within_bound(expected.float(), reference, "known results")


def test_wrong_output_fails():
    reference = decode_reference(INDICES, VALUES, WEIGHTS)
    with pytest.raises(IncorrectOutput, match="outside"):
        check_within_bound(torch.tensor([[4.0, 0.0], [-2.0, 6.001]]), reference, "wrong output")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_output_fails(value):
    reference = decode_reference(INDICES, VALUES, WEIGHTS)
    with pytest.raises(IncorrectOutput, match="non-finite"):
        check_within_bound(torch.full((2, 2), value), reference, "invalid output")
