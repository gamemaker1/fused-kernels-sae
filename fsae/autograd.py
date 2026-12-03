"""
Autograd functions for the sparse SAE products, on the k selected latents of each token.

No tensor of size tokens by d_sae is saved for the backward pass. Both functions take `order`, the
result of sort_by_latent on the indices, which the step computes once for the decoder and the encoder.
"""

import torch

from fsae import kernels


class SparseDecode(torch.autograd.Function):
    """Returns the rows sum over j of values[t, j] * weights[indices[t, j]]."""

    @staticmethod
    def forward(context, indices, values, weights, order):
        values = values.contiguous()
        context.order = order
        context.save_for_backward(indices, values, weights)
        return kernels.sparse_decode(indices, values, weights)

    @staticmethod
    def backward(context, gradient):
        indices, values, weights = context.saved_tensors
        values_gradient, weights_gradient = kernels.decode_backward(
            indices, values, gradient.contiguous(), weights, context.order
        )
        return None, values_gradient, weights_gradient, None


class SparseEncode(torch.autograd.Function):
    """
    Returns `values`, the selected pre-activations that the fused encoder computed, as a function of
    the inputs, the encoder weights and the bias.

    `weights` has one row per latent, so it is the transpose of sae_lens's W_enc.
    """

    @staticmethod
    def forward(context, inputs, weights, bias, indices, values, order):
        inputs = inputs.contiguous()
        context.order = order
        context.save_for_backward(inputs, weights, indices)
        return values.clone()

    @staticmethod
    def backward(context, gradient):
        inputs, weights, indices = context.saved_tensors
        gradient = gradient.contiguous()
        inputs_gradient = None
        if context.needs_input_grad[0]:
            inputs_gradient = kernels.sparse_decode(indices, gradient, weights)
        weights_gradient, bias_gradient = kernels.encode_backward(
            indices, gradient, inputs, weights.shape[0], context.order
        )
        return inputs_gradient, weights_gradient, bias_gradient, None, None, None
