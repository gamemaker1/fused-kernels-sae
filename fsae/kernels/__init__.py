"""
The CUDA kernels, as PyTorch operators.

We compile the kernels at the first call, with nvcc from CUDA
12 and the CUTLASS headers in FSAE_CUTLASS_INCLUDE or in the nvidia-cutlass package. The build goes
to FSAE_BUILD_DIR, or to ~/.cache/fused_sae, with one directory for each GPU architecture.
"""

import functools
import importlib.util
import os
from pathlib import Path

import torch

from fsae.kernels.fakes import register_fakes

SOURCE_DIR = Path(__file__).parent / "csrc"
SOURCES = ("bindings.cpp", "decode.cu", "encoder.cu", "scatter.cu", "backward.cu")
NAMESPACE = "fused_sae"


def build_root() -> Path:
    return Path(os.environ.get("FSAE_BUILD_DIR", Path.home() / ".cache" / "fused_sae"))


def cutlass_include() -> Path:
    # An import of cutlass_library loads the CUTLASS Python tools, so we only find its directory.
    return (
        Path(importlib.util.find_spec("cutlass_library").submodule_search_locations[0]) / "source" / "include"
    )


def compile_extension():
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
    directory = build_root() / f"sm_{major}{minor}"
    directory.mkdir(parents=True, exist_ok=True)
    cutlass = os.environ.get("FSAE_CUTLASS_INCLUDE") or cutlass_include()
    load(
        name="fused_sae_cuda",
        sources=[str(SOURCE_DIR / name) for name in SOURCES],
        # The -lineinfo flag lets ncu and compute-sanitizer show source lines.
        extra_cuda_cflags=["-O3", "-lineinfo", "--expt-relaxed-constexpr"],
        extra_include_paths=[str(cutlass)],
        build_directory=str(directory),
        is_python_module=False,
        verbose=False,
    )
    register_fakes(lambda name: f"{NAMESPACE}::{name}")
    return getattr(torch.ops, NAMESPACE)


@functools.cache
def extension():
    """Returns the operators of csrc/ops.h, as attributes such as `sparse_decode`."""
    return compile_extension()


def no_dead_latents(device) -> torch.Tensor:
    return torch.empty(0, dtype=torch.bool, device=device)


def sparse_decode(indices: torch.Tensor, values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Returns the (tokens, d_in) tensor with rows sum over j of values[t, j] * weights[indices[t, j]]."""
    return extension().sparse_decode(indices, values, weights)


def encode_tiles(
    inputs, weights, bias, scales, keep, dead=None, auxiliary_keep=0
) -> tuple[torch.Tensor, ...]:
    """
    Returns the `keep` largest pre-activations of each token in each tile of 128 latents, and their
    latents. If `dead` is a bool mask, it also returns the `auxiliary_keep` largest among the dead
    latents. csrc/encoder.cu describes the outputs.
    """
    mask = dead if dead is not None else no_dead_latents(inputs.device)
    results = extension().encode_tiles(inputs, weights, bias, scales, keep, mask, auxiliary_keep)
    return tuple(results) if dead is not None else tuple(results[:2])


def sort_by_latent(indices: torch.Tensor, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (positions, starts). positions contains the flat positions t * k + j sorted by latent. The
    selections of latent r are positions[starts[r]:starts[r + 1]].
    """
    return tuple(extension().sort_by_latent(indices, rows))


def decode_backward(indices, values, gradient, weights, order) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the gradients of sparse_decode for values and weights. `order` is from sort_by_latent."""
    return tuple(extension().decode_backward(indices, values, gradient, weights, *order))


def encode_backward(indices, gradient, inputs, rows, order) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns the gradients of the encoder weights, as (rows, d_in), and of the encoder bias, for the
    gradient of the selected pre-activations. `order` is from sort_by_latent.
    """
    return tuple(extension().encode_backward(indices, gradient, inputs, rows, *order))
