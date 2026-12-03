import pytest
import torch


def pytest_collection_modifyitems(config, items):
    """Skips every test marked `gpu` on a machine without a CUDA device."""
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="no CUDA device")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True, scope="session")
def exact_float32_matmul():
    """
    Turns TF32 off for the whole session.

    TF32 rounds matrix products to 10 mantissa bits, which breaks the float32 error bounds.
    """
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = previous
