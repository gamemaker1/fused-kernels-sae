"""
Fused CUDA kernels for the training step of TopK sparse autoencoders.

To train with sae_lens, use FusedTopKTrainingSAEConfig in place of TopKTrainingSAEConfig.
"""

PUBLIC = {
    "FusedTopKTrainingSAE": "fsae.plugin",
    "FusedTopKTrainingSAEConfig": "fsae.plugin",
}
__all__ = list(PUBLIC)


# We import each name only at its first use, so that `import fsae` does not load sae_lens or torch.
def __getattr__(name: str):
    if name not in PUBLIC:
        raise AttributeError(f"module 'fsae' has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(PUBLIC[name]), name)
