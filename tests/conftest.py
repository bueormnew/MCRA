"""Shared test fixtures and configuration for MCR-Attention tests."""

import pytest
import torch


@pytest.fixture
def small_config():
    """A small configuration suitable for fast unit testing."""
    from mcr_attention.config import MCRAttentionConfig

    return MCRAttentionConfig(
        vocab_size=256,
        d_model=64,
        d_state=32,
        num_scales=3,
        scale_min=4,
        scale_factor=2,
        dropout=0.0,
        use_input_gate=True,
        mlp_hidden=128,
        max_seq_len=64,
    )


@pytest.fixture
def batch_size():
    """Default batch size for tests."""
    return 2


@pytest.fixture
def device():
    """Device to use for tests (CPU for CI compatibility)."""
    return torch.device("cpu")
