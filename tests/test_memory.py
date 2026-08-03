"""Tests for the RecurrentScale memory module."""

import torch
import torch.nn.functional as F
import pytest

from mcr_attention.config import MCRAttentionConfig
from mcr_attention.memory import RecurrentScale


@pytest.fixture
def config_with_gate():
    """Config with input gate enabled."""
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
def config_without_gate():
    """Config with input gate disabled."""
    return MCRAttentionConfig(
        vocab_size=256,
        d_model=64,
        d_state=32,
        num_scales=3,
        scale_min=4,
        scale_factor=2,
        dropout=0.0,
        use_input_gate=False,
        mlp_hidden=128,
        max_seq_len=64,
    )


class TestRecurrentScaleInit:
    """Test module initialization."""

    def test_creates_lambda_param(self, config_with_gate):
        scale = RecurrentScale(config_with_gate, scale_length=4)
        assert hasattr(scale, "lambda_param")
        assert scale.lambda_param.shape == (32,)
        assert torch.all(scale.lambda_param == 0.0)

    def test_creates_B_matrix(self, config_with_gate):
        scale = RecurrentScale(config_with_gate, scale_length=4)
        assert scale.B_matrix.in_features == 64
        assert scale.B_matrix.out_features == 32
        assert scale.B_matrix.bias is None

    def test_creates_gate_when_enabled(self, config_with_gate):
        scale = RecurrentScale(config_with_gate, scale_length=4)
        assert hasattr(scale, "gate_proj")
        assert scale.gate_proj.in_features == 64
        assert scale.gate_proj.out_features == 32

    def test_no_gate_when_disabled(self, config_without_gate):
        scale = RecurrentScale(config_without_gate, scale_length=4)
        assert not hasattr(scale, "gate_proj")

    def test_creates_output_projection(self, config_with_gate):
        scale = RecurrentScale(config_with_gate, scale_length=4)
        assert scale.out_proj.in_features == 32
        assert scale.out_proj.out_features == 64


class TestRecurrentScaleForward:
    """Test the parallel forward pass."""

    def test_output_shape(self, config_with_gate):
        scale = RecurrentScale(config_with_gate, scale_length=8)
        x = torch.randn(2, 8, 64)
        c_k = scale(x)
        assert c_k.shape == (2, 64)

    def test_output_shape_without_gate(self, config_without_gate):
        scale = RecurrentScale(config_without_gate, scale_length=8)
        x = torch.randn(2, 8, 64)
        c_k = scale(x)
        assert c_k.shape == (2, 64)

    def test_output_shape_with_mask(self, config_with_gate):
        scale = RecurrentScale(config_with_gate, scale_length=8)
        x = torch.randn(2, 8, 64)
        mask = torch.ones(2, 8)
        mask[:, 6:] = 0  # mask last 2 positions
        c_k = scale(x, mask=mask)
        assert c_k.shape == (2, 64)

    def test_gradients_flow(self, config_with_gate):
        scale = RecurrentScale(config_with_gate, scale_length=4)
        x = torch.randn(2, 4, 64, requires_grad=True)
        c_k = scale(x)
        loss = c_k.sum()
        loss.backward()
        assert x.grad is not None
        assert scale.lambda_param.grad is not None
        assert scale.B_matrix.weight.grad is not None

    def test_mask_preserves_state(self, config_without_gate):
        """Masked positions should not update hidden state."""
        scale = RecurrentScale(config_without_gate, scale_length=4)
        x = torch.randn(1, 4, 64)

        # All valid
        mask_all_valid = torch.ones(1, 4)
        c_all = scale(x, mask=mask_all_valid)

        # Last 2 masked — should give same result as processing only first 2
        mask_partial = torch.ones(1, 4)
        mask_partial[:, 2:] = 0
        c_partial = scale(x, mask=mask_partial)

        # Result from only the first 2 tokens
        c_short = scale(x[:, :2, :])

        # c_partial should equal c_short (processing 2 valid + 2 masked = processing 2 only)
        assert torch.allclose(c_partial, c_short, atol=1e-5)


class TestRecurrentScaleStep:
    """Test the streaming single-step recurrence."""

    def test_output_shapes(self, config_with_gate):
        scale = RecurrentScale(config_with_gate, scale_length=4)
        e_t = torch.randn(2, 64)
        h_prev = torch.zeros(2, 32)
        c_k, h_new = scale.step(e_t, h_prev)
        assert c_k.shape == (2, 64)
        assert h_new.shape == (2, 32)

    def test_zero_state_first_step(self, config_without_gate):
        """First step with zero hidden state should be same as forward with 1 token."""
        scale = RecurrentScale(config_without_gate, scale_length=4)
        e_t = torch.randn(1, 64)
        h_prev = torch.zeros(1, 32)

        c_step, h_step = scale.step(e_t, h_prev)
        c_fwd = scale(e_t.unsqueeze(1))  # [1, 1, 64] -> [1, 64]

        assert torch.allclose(c_step, c_fwd, atol=1e-5)

    def test_streaming_matches_parallel(self, config_without_gate):
        """Streaming N steps should match parallel forward of N tokens."""
        scale = RecurrentScale(config_without_gate, scale_length=4)
        scale.eval()

        x = torch.randn(1, 4, 64)

        # Parallel forward
        c_parallel = scale(x)

        # Streaming: step through each token
        h = torch.zeros(1, 32)
        for t in range(4):
            c_k, h = scale.step(x[:, t, :], h)

        # Final c_k from streaming should match parallel
        assert torch.allclose(c_k, c_parallel, atol=1e-5)

    def test_streaming_matches_parallel_with_gate(self, config_with_gate):
        """Same test but with input gate enabled."""
        scale = RecurrentScale(config_with_gate, scale_length=4)
        scale.eval()

        x = torch.randn(1, 4, 64)

        # Parallel forward
        c_parallel = scale(x)

        # Streaming
        h = torch.zeros(1, 32)
        for t in range(4):
            c_k, h = scale.step(x[:, t, :], h)

        assert torch.allclose(c_k, c_parallel, atol=1e-5)


class TestDecayProperties:
    """Test decay computation properties."""

    def test_decay_strictly_in_zero_one(self, config_with_gate):
        """Decay values must be strictly in (0, 1) for typical parameter ranges."""
        scale = RecurrentScale(config_with_gate, scale_length=4)

        # Test with various lambda_param values within practical range
        for val in [-10.0, -1.0, 0.0, 1.0, 10.0, 100.0]:
            scale.lambda_param.data.fill_(val)
            a = torch.exp(-F.softplus(scale.lambda_param))
            assert torch.all(a > 0.0), f"Decay not > 0 for lambda={val}"
            assert torch.all(a < 1.0), f"Decay not < 1 for lambda={val}"

    def test_decay_bounded_at_extremes(self, config_with_gate):
        """At extreme negative lambda, decay approaches 1 but stays in [0, 1]."""
        scale = RecurrentScale(config_with_gate, scale_length=4)
        scale.lambda_param.data.fill_(-100.0)
        a = torch.exp(-F.softplus(scale.lambda_param))
        assert torch.all(a >= 0.0)
        assert torch.all(a <= 1.0)

    def test_larger_lambda_means_smaller_decay(self, config_with_gate):
        """Larger lambda → larger softplus → more negative log_a → smaller decay."""
        scale = RecurrentScale(config_with_gate, scale_length=4)

        scale.lambda_param.data.fill_(0.0)
        a_zero = torch.exp(-F.softplus(scale.lambda_param)).clone()

        scale.lambda_param.data.fill_(5.0)
        a_five = torch.exp(-F.softplus(scale.lambda_param)).clone()

        assert torch.all(a_five < a_zero)
