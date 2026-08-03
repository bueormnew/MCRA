"""Tests for AttentionRouter module."""

import math

import torch
import pytest

from mcr_attention.config import MCRAttentionConfig
from mcr_attention.router import AttentionRouter


@pytest.fixture
def router_config():
    """Config suitable for testing the router."""
    return MCRAttentionConfig(
        vocab_size=256,
        d_model=64,
        d_state=32,
        num_scales=4,
        scale_min=4,
        scale_factor=2,
        dropout=0.0,
        use_input_gate=True,
        mlp_hidden=128,
        max_seq_len=64,
    )


@pytest.fixture
def router(router_config):
    """Create an AttentionRouter instance."""
    return AttentionRouter(router_config)


class TestAttentionRouterShape:
    """Tests for output shapes of the AttentionRouter."""

    def test_output_shape(self, router, router_config):
        """Output should be [B, d_model]."""
        B, K, d = 2, router_config.num_scales, router_config.d_model
        C = torch.randn(B, K, d)
        e_N = torch.randn(B, d)
        y = router(C, e_N)
        assert y.shape == (B, d)

    def test_output_shape_single_batch(self, router, router_config):
        """Should work with batch size 1."""
        K, d = router_config.num_scales, router_config.d_model
        C = torch.randn(1, K, d)
        e_N = torch.randn(1, d)
        y = router(C, e_N)
        assert y.shape == (1, d)

    def test_output_shape_large_batch(self, router, router_config):
        """Should work with larger batch sizes."""
        B, K, d = 16, router_config.num_scales, router_config.d_model
        C = torch.randn(B, K, d)
        e_N = torch.randn(B, d)
        y = router(C, e_N)
        assert y.shape == (B, d)


class TestAttentionRouterWeights:
    """Tests for attention weight properties."""

    def test_attention_weights_sum_to_one(self, router, router_config):
        """Attention weights α should sum to 1.0 along K dimension."""
        B, K, d = 3, router_config.num_scales, router_config.d_model
        C = torch.randn(B, K, d)
        e_N = torch.randn(B, d)

        # Extract intermediate attention weights manually
        c_K = C[:, -1, :]
        q_input = torch.cat([c_K, e_N], dim=-1)
        q = router.W_q(q_input).unsqueeze(1)
        K_a = router.W_k(C)
        scores = torch.matmul(q, K_a.transpose(-2, -1)) / math.sqrt(router.d_k)
        alpha = torch.softmax(scores, dim=-1)

        # α should sum to 1 along K dimension
        alpha_sum = alpha.sum(dim=-1)
        assert torch.allclose(alpha_sum, torch.ones_like(alpha_sum), atol=1e-6)

    def test_attention_weights_shape_is_1xK(self, router, router_config):
        """Attention weights should have shape [B, 1, K] — never K×K."""
        B, K, d = 2, router_config.num_scales, router_config.d_model
        C = torch.randn(B, K, d)
        e_N = torch.randn(B, d)

        # Extract intermediate attention weights
        c_K = C[:, -1, :]
        q_input = torch.cat([c_K, e_N], dim=-1)
        q = router.W_q(q_input).unsqueeze(1)
        K_a = router.W_k(C)
        scores = torch.matmul(q, K_a.transpose(-2, -1)) / math.sqrt(router.d_k)
        alpha = torch.softmax(scores, dim=-1)

        assert alpha.shape == (B, 1, K)

    def test_attention_weights_non_negative(self, router, router_config):
        """Softmax output should always be non-negative."""
        B, K, d = 2, router_config.num_scales, router_config.d_model
        C = torch.randn(B, K, d)
        e_N = torch.randn(B, d)

        c_K = C[:, -1, :]
        q_input = torch.cat([c_K, e_N], dim=-1)
        q = router.W_q(q_input).unsqueeze(1)
        K_a = router.W_k(C)
        scores = torch.matmul(q, K_a.transpose(-2, -1)) / math.sqrt(router.d_k)
        alpha = torch.softmax(scores, dim=-1)

        assert (alpha >= 0).all()


class TestAttentionRouterResidual:
    """Tests for the residual connection and normalization."""

    def test_residual_connection_effect(self, router_config):
        """Output should differ from e_N (residual adds information)."""
        router = AttentionRouter(router_config)
        router.eval()
        B, K, d = 2, router_config.num_scales, router_config.d_model
        C = torch.randn(B, K, d)
        e_N = torch.randn(B, d)
        y = router(C, e_N)
        # y should not equal e_N exactly (z adds information)
        assert not torch.allclose(y, e_N, atol=1e-6)

    def test_deterministic_in_eval_mode(self, router_config):
        """In eval mode (no dropout), output should be deterministic."""
        router = AttentionRouter(router_config)
        router.eval()
        B, K, d = 2, router_config.num_scales, router_config.d_model
        C = torch.randn(B, K, d)
        e_N = torch.randn(B, d)
        y1 = router(C, e_N)
        y2 = router(C, e_N)
        assert torch.allclose(y1, y2)


class TestAttentionRouterGradients:
    """Tests for gradient flow through the router."""

    def test_gradients_flow_to_inputs(self, router, router_config):
        """Gradients should flow back to both C and e_N."""
        B, K, d = 2, router_config.num_scales, router_config.d_model
        C = torch.randn(B, K, d, requires_grad=True)
        e_N = torch.randn(B, d, requires_grad=True)
        y = router(C, e_N)
        loss = y.sum()
        loss.backward()
        assert C.grad is not None
        assert e_N.grad is not None

    def test_gradients_flow_to_parameters(self, router, router_config):
        """Gradients should flow to all weight parameters."""
        B, K, d = 2, router_config.num_scales, router_config.d_model
        C = torch.randn(B, K, d)
        e_N = torch.randn(B, d)
        y = router(C, e_N)
        loss = y.sum()
        loss.backward()

        assert router.W_q.weight.grad is not None
        assert router.W_q.bias.grad is not None
        assert router.W_k.weight.grad is not None
        assert router.W_v.weight.grad is not None
        assert router.W_o.weight.grad is not None
        assert router.norm.weight.grad is not None


class TestAttentionRouterParameters:
    """Tests for parameter shapes and configuration."""

    def test_query_weight_shape(self, router, router_config):
        """W_q should be [d_model, 2*d_model] (nn.Linear convention is transposed)."""
        d = router_config.d_model
        assert router.W_q.weight.shape == (d, 2 * d)

    def test_query_bias_shape(self, router, router_config):
        """b_q should be [d_model]."""
        d = router_config.d_model
        assert router.W_q.bias.shape == (d,)

    def test_key_weight_shape(self, router, router_config):
        """W_k should be [d_model, d_model]."""
        d = router_config.d_model
        assert router.W_k.weight.shape == (d, d)

    def test_value_weight_shape(self, router, router_config):
        """W_v should be [d_model, d_model]."""
        d = router_config.d_model
        assert router.W_v.weight.shape == (d, d)

    def test_output_weight_shape(self, router, router_config):
        """W_o should be [d_model, d_model]."""
        d = router_config.d_model
        assert router.W_o.weight.shape == (d, d)

    def test_no_bias_on_keys_values_output(self, router):
        """W_k, W_v, W_o should not have bias."""
        assert router.W_k.bias is None
        assert router.W_v.bias is None
        assert router.W_o.bias is None


class TestAttentionRouterDropout:
    """Tests for dropout behavior."""

    def test_dropout_active_in_train_mode(self):
        """With high dropout, outputs should vary between forward passes in train mode."""
        config = MCRAttentionConfig(
            vocab_size=256,
            d_model=64,
            d_state=32,
            num_scales=4,
            scale_min=4,
            scale_factor=2,
            dropout=0.5,
            use_input_gate=True,
            mlp_hidden=128,
            max_seq_len=64,
        )
        router = AttentionRouter(config)
        router.train()
        B, K, d = 2, config.num_scales, config.d_model
        C = torch.randn(B, K, d)
        e_N = torch.randn(B, d)

        # Multiple forward passes should differ due to dropout
        results = [router(C, e_N) for _ in range(10)]
        all_same = all(torch.allclose(results[0], r) for r in results[1:])
        assert not all_same, "Dropout should cause variance in train mode"

    def test_no_dropout_in_eval_mode(self):
        """In eval mode, dropout should be disabled regardless of config."""
        config = MCRAttentionConfig(
            vocab_size=256,
            d_model=64,
            d_state=32,
            num_scales=4,
            scale_min=4,
            scale_factor=2,
            dropout=0.5,
            use_input_gate=True,
            mlp_hidden=128,
            max_seq_len=64,
        )
        router = AttentionRouter(config)
        router.eval()
        B, K, d = 2, config.num_scales, config.d_model
        C = torch.randn(B, K, d)
        e_N = torch.randn(B, d)

        y1 = router(C, e_N)
        y2 = router(C, e_N)
        assert torch.allclose(y1, y2)
