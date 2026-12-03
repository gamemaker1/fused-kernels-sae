"""
The fused training step as the sae_lens architecture "fused_topk".

A trained SAE saves as a "topk" SAE, so sae_lens loads it without this package.
"""

from dataclasses import dataclass

import torch
from sae_lens import TopKSAEConfig, TopKTrainingSAE, TopKTrainingSAEConfig
from sae_lens.registry import SAE_TRAINING_CLASS_REGISTRY, register_sae_training_class
from sae_lens.saes.sae import TrainStepInput, TrainStepOutput

from fsae import kernels
from fsae.autograd import SparseDecode, SparseEncode
from fsae.selection import select

ARCHITECTURE = "fused_topk"


@dataclass
class FusedTopKTrainingSAEConfig(TopKTrainingSAEConfig):
    @classmethod
    def architecture(cls) -> str:
        return ARCHITECTURE

    def get_inference_config_class(self) -> type[TopKSAEConfig]:
        return TopKSAEConfig


class FusedTopKTrainingSAE(TopKTrainingSAE):
    """
    A TopKTrainingSAE whose training step runs on the fused kernels.

    The weights, config and saved files are the same as those of TopKTrainingSAE. The encode and
    decode methods stay on the PyTorch code of sae_lens.
    """

    def __init__(self, cfg: FusedTopKTrainingSAEConfig, use_error_term: bool = False):
        super().__init__(cfg, use_error_term)
        if self.cfg.dtype != "float32":
            raise ValueError("the fused kernels expect float32 weights")
        # The number of tokens of the last step that we computed again densely.
        self.fallback = 0
        self.auxiliary_fallback = 0

    def encode_selected(self, inputs, encoder, selection, norms, order):
        """
        Returns the selected pre-activations as a function of the encoder parameters.

        If sae_lens rescales activations by the decoder norms, the selected values are rescaled the
        same way, so the gradient also reaches W_dec.
        """
        indices, values = selection.indices, selection.values
        if norms is not None:
            values = values / norms[indices]
        values = SparseEncode.apply(inputs, encoder, self.b_enc, indices, values, order)
        return values if norms is None else values * norms[indices]

    def decode_selected(self, indices, values, norms, order):
        """Returns activations @ W_dec for activations that are zero outside `indices`, without b_dec."""
        if norms is not None:
            values = values / norms[indices]
        return SparseDecode.apply(indices, values, self.W_dec, order)

    def training_forward_pass(self, step_input: TrainStepInput) -> TrainStepOutput:
        inputs = self.process_sae_in(step_input.sae_in).contiguous()
        # sae_lens stores W_enc as (d_in, d_sae). The kernels read one row per latent.
        encoder = self.W_enc.T.contiguous()
        norms = self.W_dec.norm(dim=-1) if self.cfg.rescale_acts_by_decoder_norm else None
        dead = step_input.dead_neuron_mask
        dead_count = 0 if dead is None else int(dead.sum())

        selection = select(
            inputs,
            self.W_enc,
            self.b_enc,
            self.cfg.k,
            None if norms is None else norms.detach(),
            dead if dead_count > 0 else None,
            min(self.cfg.d_in // 2, dead_count),
        )
        self.fallback = selection.fallback
        if selection.auxiliary is not None:
            self.auxiliary_fallback = selection.auxiliary.fallback
        indices = selection.indices
        order = kernels.sort_by_latent(indices, self.cfg.d_sae)
        values = self.encode_selected(inputs, encoder, selection, norms, order).relu()
        decoded = self.decode_selected(indices, values, norms, order) + self.b_dec
        reconstruction = self.run_time_activation_norm_fn_out(decoded)

        mse = self.mse_loss_fn(reconstruction, step_input.sae_in).sum(dim=-1).mean()
        auxiliary = self.auxk_loss(step_input, inputs, reconstruction, encoder, norms, selection, dead_count)

        # The trainer accepts sparse activations to count L0 and dead latents.
        tokens = torch.arange(indices.shape[0], device=indices.device).repeat_interleave(self.cfg.k)
        features = torch.sparse_coo_tensor(
            torch.stack([tokens, indices.flatten()]),
            values.detach().flatten(),
            (indices.shape[0], self.cfg.d_sae),
        )
        return TrainStepOutput(
            sae_in=step_input.sae_in,
            sae_out=reconstruction,
            feature_acts=features,
            # The trainer does not read the pre-activations, and the fused step never builds them.
            hidden_pre=inputs.new_empty(0),
            loss=mse + auxiliary,
            losses={"mse_loss": mse, "auxiliary_reconstruction_loss": auxiliary},
            metrics={
                "fallback_tokens": selection.fallback,
                "auxiliary_fallback_tokens": self.auxiliary_fallback,
            },
        )

    def auxk_loss(self, step_input, inputs, reconstruction, encoder, norms, selection, dead_count):
        """
        Returns the AuxK loss of TopKTrainingSAE.calculate_topk_aux_loss, from the largest
        pre-activations among the `dead_count` dead latents in `selection.auxiliary`.
        """
        if dead_count == 0:
            return reconstruction.new_tensor(0.0)
        scale = min(dead_count / (self.cfg.d_in // 2), 1.0)
        auxiliary = selection.auxiliary
        order = kernels.sort_by_latent(auxiliary.indices, self.cfg.d_sae)
        values = self.encode_selected(inputs, encoder, auxiliary, norms, order)
        estimate = self.decode_selected(auxiliary.indices, values, norms, order)
        residual = (step_input.sae_in - reconstruction).detach()
        error = (estimate - residual).pow(2).sum(dim=-1).mean()
        return self.cfg.aux_loss_coefficient * scale * error


if ARCHITECTURE not in SAE_TRAINING_CLASS_REGISTRY:
    register_sae_training_class(ARCHITECTURE, FusedTopKTrainingSAE, FusedTopKTrainingSAEConfig)
