"""Tests for RMSNorm normalization layer."""

import torch

from mcr_attention.norm import RMSNorm


class TestRMSNorm:
    def test_output_shape_matches_input(self):
        norm = RMSNorm(d_model=64)
        x = torch.randn(2, 10, 64)
        assert norm(x).shape == x.shape

    def test_weight_initialized_to_ones(self):
        assert torch.allclose(RMSNorm(d_model=32).weight, torch.ones(32))

    def test_weight_is_learnable(self):
        norm = RMSNorm(d_model=16)
        assert isinstance(norm.weight, torch.nn.Parameter)
        assert norm.weight.requires_grad

    def test_default_eps(self):
        assert RMSNorm(d_model=64).eps == 1e-6

    def test_custom_eps(self):
        assert RMSNorm(d_model=64, eps=1e-5).eps == 1e-5

    def test_normalization_correctness(self):
        d, eps = 8, 1e-6
        norm = RMSNorm(d_model=d, eps=eps)
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]])
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        assert torch.allclose(norm(x), x / rms, atol=1e-5)

    def test_unit_norm_property(self):
        norm = RMSNorm(d_model=128)
        out = norm(torch.randn(4, 32, 128))
        output_rms = torch.sqrt(out.pow(2).mean(dim=-1))
        assert torch.allclose(output_rms, torch.ones_like(output_rms), atol=1e-4)

    def test_zero_input_stability(self):
        norm = RMSNorm(d_model=16)
        out = norm(torch.zeros(1, 16))
        assert not torch.isnan(out).any()
        assert torch.allclose(out, torch.zeros(1, 16))

    def test_fp16_stability(self):
        """No NaNs in half precision (the reason V3 upcasts internally)."""
        norm = RMSNorm(d_model=64)
        x = torch.randn(2, 8, 64).half()
        out = norm(x)
        assert not torch.isnan(out).any()
        assert out.dtype == torch.float16

    def test_gradient_flows(self):
        norm = RMSNorm(d_model=32)
        x = torch.randn(2, 32, requires_grad=True)
        norm(x).sum().backward()
        assert x.grad is not None and norm.weight.grad is not None
