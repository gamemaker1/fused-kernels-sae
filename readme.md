# Fused Kernels for Sparse Autoencoders

Faster training of TopK sparse autoencoders (SAEs) in
[`sae_lens`](https://github.com/decoderesearch/SAELens).

This package adds the SAE architecture `fused_topk` to `sae_lens`. Its training step uses fused
CUDA kernels, which compute only the k selected latents of each token. The trained SAE is an
ordinary `topk` SAE.

We measured the speed on SAEs for Gemma 3 270M, Qwen3 0.6B, Gemma 3 1B and Qwen3 1.7B. On an RTX
2080 Ti, the fused training step is 2.90 to 3.10 times faster than the dense step under
`torch.compile`. On an L40S and an RTX 4090, it is 2.45 to 2.84 times faster. For runs from the same
seed, the explained variance of the fused SAEs is within 0.0003 of the dense SAEs.

## Requirements

- An NVIDIA GPU with compute capability 7.5 or higher (Turing or newer)
- Python 3.11 to 3.13, PyTorch 2.13 or newer, and `sae_lens` 6.50 or newer
- `nvcc` from CUDA 12
- Weights in float32

## Installation

```sh
uv add git+https://github.com/gamemaker1/fused-kernels-sae
```

At the first call, the package compiles the kernels for the GPU with `nvcc`. It keeps the build in
`~/.cache/fused_sae`.

## Usage

Use `FusedTopKTrainingSAEConfig` in place of `TopKTrainingSAEConfig`. All other settings stay the
same.

```python
from sae_lens import LanguageModelSAERunnerConfig, LanguageModelSAETrainingRunner

from fsae import FusedTopKTrainingSAEConfig

config = LanguageModelSAERunnerConfig(
    sae=FusedTopKTrainingSAEConfig(d_in=1024, d_sae=32768, k=32, dtype="float32"),
    model_class_name="AutoModelForCausalLM",
    model_name="Qwen/Qwen3-0.6B",
    hook_name="model.layers.14",
    dataset_path="NeelNanda/pile-10k",
    training_tokens=20_000_000,
)
sae = LanguageModelSAETrainingRunner(config).run()
```

`sae_lens` saves the trained SAE as a `topk` SAE. To load it, this package is not necessary:

```python
from sae_lens import SAE

sae = SAE.load_from_disk("path/to/sae")
```

## Configuration

| Environment variable   | Effect                                                                    |
| ---------------------- | ------------------------------------------------------------------------- |
| `FSAE_BUILD_DIR`       | The directory for the local build.                                        |
| `FSAE_CUTLASS_INCLUDE` | The CUTLASS headers for the local build. The default is `nvidia-cutlass`. |

## Limitations

- Only the training step uses the fused kernels. `encode` and `decode` use the PyTorch code of
  `sae_lens`.
- The kernels support only float32 weights.

## Method

In the dense training step of `sae_lens`, the scores of all n latents of each token are in a table
in GPU memory. Five of the six matrix products of the step multiply zeros. In the fused encoder, we select
the largest scores of each tile while the scores are still on the chip. With a check, we mark each
token whose top k can be incomplete, and we compute these tokens again densely. So the selection is
the same as a dense top k, up to rounding. With two fused backward kernels, we compute the weight
gradients in one pass over the selected latents.

The method, the measurements and the comparison with other kernels are in the report,
[docs/report.pdf](docs/report.pdf).

## Development

To run the tests, use a machine with an NVIDIA GPU:

```sh
uv run pytest
```

The tests compare each kernel with a float64 reference, and the training step with the dense step of
`sae_lens`.

## License

MIT. The license text is in [license](license).
