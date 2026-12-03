"""Tests the fused training step against the dense step of sae_lens's TopKTrainingSAE."""

import pytest
import torch
from sae_lens import TopKTrainingSAE
from sae_lens.saes.sae import TrainStepInput

from fsae import FusedTopKTrainingSAE, FusedTopKTrainingSAEConfig

pytestmark = pytest.mark.gpu

TOKENS = 256
# The largest gradient difference, relative to the largest dense gradient entry.
GRADIENT_TOLERANCE = 1e-4
# A token is a near-tie if its k-th and (k+1)-th largest pre-activations differ by less than this share
# of its largest magnitude. Then float32 rounding can select either latent.
TIE_GAP = 1e-5


def near_ties(preactivations, k):
    if k >= preactivations.shape[-1]:
        return torch.zeros(preactivations.shape[0], dtype=torch.bool, device=preactivations.device)
    values = preactivations.topk(k + 1, dim=-1).values
    scale = values.masked_fill(~values.isfinite(), 0.0).abs().amax(dim=-1).clamp_min(1e-30)
    return (values[:, k - 1] - values[:, k]) < TIE_GAP * scale


@torch.no_grad()
def tied_tokens(sae, sae_in, dead):
    """Returns the tokens with a near-tie at the cut-off of the top-k or the AuxK selection."""
    preactivations = sae.process_sae_in(sae_in) @ sae.W_enc + sae.b_enc
    if sae.cfg.rescale_acts_by_decoder_norm:
        preactivations = preactivations * sae.W_dec.norm(dim=-1)
    tied = near_ties(preactivations, sae.cfg.k)
    count = int(dead.sum())
    if count > 0:
        masked = preactivations.masked_fill(~dead, float("-inf"))
        tied |= near_ties(masked, min(sae.cfg.d_in // 2, count))
    return tied


@pytest.mark.parametrize("rescale", [False, True], ids=["plain", "decoder-norm"])
@pytest.mark.parametrize("dead_fraction", [0.0, 0.3], ids=["no-auxk", "auxk"])
def test_step_matches_sae_lens(dead_fraction, rescale):
    config = FusedTopKTrainingSAEConfig(
        d_in=640, d_sae=4096, k=64, dtype="float32", device="cuda", rescale_acts_by_decoder_norm=rescale
    )
    torch.manual_seed(0)
    dense = TopKTrainingSAE(config)
    fused = FusedTopKTrainingSAE(config)
    fused.load_state_dict(dense.state_dict())
    sae_in = torch.randn(TOKENS, config.d_in, device="cuda")
    dead = torch.rand(config.d_sae, device="cuda") < dead_fraction
    tied = tied_tokens(dense, sae_in, dead)
    step = TrainStepInput(
        sae_in=sae_in[~tied],
        coefficients={},
        dead_neuron_mask=dead,
        n_training_steps=0,
        is_logging_step=False,
    )
    outputs = []
    for sae in (dense, fused):
        output = sae.training_forward_pass(step)
        output.loss.backward()
        outputs.append(output)
    for name, value in outputs[0].losses.items():
        assert outputs[1].losses[name].item() == pytest.approx(value.item(), rel=1e-5, abs=1e-7), name
    assert fused.fallback < TOKENS
    gradients = dict(fused.named_parameters())
    for name, parameter in dense.named_parameters():
        difference = (parameter.grad - gradients[name].grad).abs().max()
        assert difference <= GRADIENT_TOLERANCE * parameter.grad.abs().max(), name
