"""Tests for the V3 AttentionRouter (1xK attention, per-position and streaming)."""

import math

import pytest
import torch
import torch.nn.functional as F

from mcr_attention.config import MCRConfig
from mcr_attention.router import AttentionRouter


@pytest.fixture
def router_config():
    return MCRConfig(
        vocab_size=256, d_model=64, d_state=32, num_scales=4, num_layers=1,
        scale_min=8, scale_factor=2, dropout=0.0, mlp_hidden=0, ffn_hidden=0, max_seq_len=64,
    )


@pytest.fixture
def router(router_config):
    return AttentionRouter(router_config)


class TestRouterCausal:
    def test_forward_causal_shape(self, router, router_config):
        B, N, K, d = 2, 16, router_config.num_scales, router_config.d_model
        C = torch.randn(B, N, K, d)
        q = torch.randn(B, N, d)
        assert router.forward_causal(C, q).shape == (B, N, d)

    def test_step_shape(self, router, router_config):
        B, K, d = 2, router_config.num_scales, router_config.d_model
        C = torch.randn(B, K, d)
        q = torch.randn(B, d)
        assert router.step(C, q).shape == (B, d)

    def test_step_matches_causal_single_position(self, router, router_config):
        """Streaming step at one position == causal forward at N=1."""
        B, K, d = 1, router_config.num_scales, router_config.d_model
        C = torch.randn(B, K, d)
        q = torch.randn(B, d)
        z_step = router.step(C, q)
        z_causal = router.forward_causal(C.unsqueeze(1), q.unsqueeze(1)).squeeze(1)
        assert torch.allclose(z_step, z_causal, atol=1e-5)


class TestRouterAttentionMath:
    def test_attention_weights_sum_to_one(self, router, router_config):
        B, K, d = 3, router_config.num_scales, router_config.d_model
        C = torch.randn(B, K, d)
        q = torch.randn(B, d)
        c_K = C[:, -1, :]
        Q = router.W_q(torch.cat([c_K, q], -1))
        scores = (router.W_k(C) * Q.unsqueeze(1)).sum(-1) * router.scale
        alpha = F.softmax(scores, dim=-1)
        assert torch.allclose(alpha.sum(-1), torch.ones(B), atol=1e-6)

    def test_weights_non_negative(self, router, router_config):
        B, K, d = 2, router_config.num_scales, router_config.d_model
        C = torch.randn(B, K, d)
        q = torch.randn(B, d)
        c_K = C[:, -1, :]
        Q = router.W_q(torch.cat([c_K, q], -1))
        scores = (router.W_k(C) * Q.unsqueeze(1)).sum(-1) * router.scale
        alpha = F.softmax(scores, dim=-1)
        assert (alpha >= 0).all()

    def test_decays_in_zero_one_when_initialized(self, router_config):
        """Larger nominal scale => weaker decay => larger a (longer memory)."""
        from mcr_attention.memory import _geometric_lambda
        import torch.nn.functional as Fn
        a_short = torch.exp(-Fn.softplus(torch.tensor(_geometric_lambda(8))))
        a_long = torch.exp(-Fn.softplus(torch.tensor(_geometric_lambda(128))))
        assert a_long > a_short  # long scale retains more
        assert 0.0 < a_short < 1.0 and 0.0 < a_long < 1.0


class TestRouterGradients:
    def test_gradients_flow(self, router, router_config):
        B, N, K, d = 2, 8, router_config.num_scales, router_config.d_model
        C = torch.randn(B, N, K, d, requires_grad=True)
        q = torch.randn(B, N, d, requires_grad=True)
        router.forward_causal(C, q).sum().backward()
        assert C.grad is not None and q.grad is not None
        assert router.W_q.weight.grad is not None
        assert router.W_k.weight.grad is not None
        assert router.W_v.weight.grad is not None
        assert router.W_o.weight.grad is not None

    def test_no_internal_norm_or_bias_on_kv(self, router):
        # V3 router returns z only; norm/residual live in the block.
        assert not hasattr(router, "norm")
        assert router.W_k.bias is None and router.W_v.bias is None and router.W_o.bias is None
