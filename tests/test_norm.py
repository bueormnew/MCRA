"""Tests for RMSNorm normalization layer."""

import torch
import pytest

from mcr_attention.norm import RMSNorm


class TestRMSNorm:
    """Unit tests for RMSNorm."""

    def test_output_shape_matches_input(self):
        """Output shape should match input shape for various batch dims."""
        norm = RMSNorm(d_model=64)
        x = torch.randn(2, 10, 64)
        out = norm(x)
        assert out.shape == x.shape

    def test_weight_initialized_to_ones(self):
        """Learnable weight parameter should be initialized to ones."""
        norm = RMSNorm(d_model=32)
        assert torch.allclose(norm.weight, torch.ones(32))

    def test_weight_is_learnable_parameter(self):
        """Weight should be a nn.Parameter (learnable)."""
        norm = RMSNorm(d_model=16)
        assert isinstance(norm.weight, torch.nn.Parameter)
        assert norm.weight.requires_grad is True

    def test_default_eps(self):
        """Default epsilon should be 1e-8."""
        norm = RMSNorm(d_model=64)
        assert norm.eps == 1e-8

    def test_custom_eps(self):
        """Custom epsilon should be stored correctly."""
        norm = RMSNorm(d_model=64, eps=1e-5)
        assert norm.eps == 1e-5

    def test_normalization_correctness(self):
        """RMSNorm should compute x / sqrt(mean(x^2) + eps) * weight."""
        d_model = 8
        eps = 1e-8
        norm = RMSNorm(d_model=d_model, eps=eps)

        x = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]])

        # Manual computation
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        expected = x / rms  # weight is ones, so no scaling effect

        out = norm(x)
        assert torch.allclose(out, expected, atol=1e-6)

    def test_unit_norm_property(self):
        """With weight=1, output should have RMS close to 1."""
        norm = RMSNorm(d_model=128)
        x = torch.randn(4, 32, 128)
        out = norm(x)

        # RMS of output should be approximately 1.0
        output_rms = torch.sqrt(out.pow(2).mean(dim=-1))
        assert torch.allclose(output_rms, torch.ones_like(output_rms), atol=1e-5)

    def test_zero_input_stability(self):
        """Should handle zero input without NaN due to eps."""
        norm = RMSNorm(d_model=16, eps=1e-8)
        x = torch.zeros(1, 16)
        out = norm(x)
        assert not torch.isnan(out).any()
        assert torch.allclose(out, torch.zeros(1, 16))

    def test_gradient_flows(self):
        """Gradients should flow through the normalization."""
        norm = RMSNorm(d_model=32)
        x = torch.randn(2, 32, requires_grad=True)
        out = norm(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert norm.weight.grad is not None
