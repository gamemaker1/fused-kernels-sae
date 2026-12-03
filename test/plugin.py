"""Tests the sae_lens architecture "fused_topk" and the schemas and fakes of the operators."""

import pytest
import torch
from sae_lens import SAE, TopKSAE, TrainingSAE, TrainingSAEConfig

from fsae import FusedTopKTrainingSAE, FusedTopKTrainingSAEConfig
from fsae.kernels import extension

pytestmark = pytest.mark.gpu


def config() -> FusedTopKTrainingSAEConfig:
    return FusedTopKTrainingSAEConfig(d_in=640, d_sae=4096, k=32, dtype="float32", device="cuda")


def test_sae_lens_builds_the_fused_sae_from_a_config_dict():
    rebuilt = TrainingSAEConfig.from_dict(config().to_dict())
    assert isinstance(rebuilt, FusedTopKTrainingSAEConfig)
    assert isinstance(TrainingSAE.from_dict(rebuilt.to_dict()), FusedTopKTrainingSAE)


def test_saved_sae_loads_as_a_topk_sae(tmp_path):
    FusedTopKTrainingSAE(config()).save_inference_model(tmp_path)
    assert isinstance(SAE.load_from_disk(tmp_path, device="cuda"), TopKSAE)


ARGUMENTS = {
    "sparse_decode": lambda t: (t["indices"], t["values"], t["weights"]),
    "encode_tiles": lambda t: (t["inputs"], t["encoder"], t["bias"], t["scales"], 5, t["dead"], 3),
    "sort_by_latent": lambda t: (t["indices"], 4096),
    "decode_backward": lambda t: (t["indices"], t["values"], t["inputs"], t["weights"], *t["order"]),
    "encode_backward": lambda t: (t["indices"], t["values"], t["inputs"], 4096, *t["order"]),
}


@pytest.mark.parametrize("name", ARGUMENTS)
def test_operator_schema_and_fake(name):
    operators = extension()
    tensors = {
        "inputs": torch.randn(64, 640, device="cuda"),
        "weights": torch.randn(4096, 640, device="cuda"),
        "encoder": torch.randn(640, 4096, device="cuda"),
        "bias": torch.randn(4096, device="cuda"),
        "scales": torch.ones(4096, device="cuda"),
        "dead": torch.rand(4096, device="cuda") < 0.3,
        "indices": torch.randint(0, 4096, (64, 32), device="cuda"),
        "values": torch.randn(64, 32, device="cuda"),
    }
    tensors["order"] = operators.sort_by_latent(tensors["indices"], 4096)
    torch.library.opcheck(
        getattr(operators, name).default,
        ARGUMENTS[name](tensors),
        test_utils=("test_schema", "test_faketensor"),
    )
