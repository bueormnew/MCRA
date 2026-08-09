"""Shared test fixtures and configuration for MCR-Attention V3.0 tests."""

import pytest
import torch

from mcr_attention.config import MCRConfig


@pytest.fixture
def small_config():
    """A small configuration suitable for fast unit testing."""
    return MCRConfig(
        vocab_size=256,
        d_model=64,
        d_state=32,
        num_scales=3,
        num_layers=2,
        scale_min=8,
        scale_factor=2,
        dropout=0.0,
        use_input_gate=True,
        use_rope=True,
        mlp_hidden=0,
        ffn_hidden=0,
        max_seq_len=128,
    )


@pytest.fixture
def batch_size():
    """Default batch size for tests."""
    return 2


@pytest.fixture
def device():
    """Device to use for tests (CPU for CI compatibility)."""
    return torch.device("cpu")
