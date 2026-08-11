"""Tests for the V4 MultiScaleMemory module (batched scales + chunked scan)."""

import math

import torch
import torch.nn.functional as F
import pytest

from mcr_attention.config import MCRConfig
from mcr_attention.memory import MultiScaleMemory, _geometric_lambda


@pytest.fixture
def cfg():
    return MCRConfig(
        vocab_size=256, d_model=64, d_state=32, num_scales=3, num_layers=1,
        scale_min=8, scale_factor=2, dropout=0.0, use_input_gate=True,
        mlp_hidden=0, ffn_hidden=0, max_seq_len=64,
    )


class TestScaleInit:
    def test_geometric_init_differs_per_scale(self, cfg):
        m = MultiScaleMemory(cfg)
        assert m.lambda_param.shape == (cfg.num_scales, cfg.d_state)
        a = torch.exp(-F.softplus(m.lambda_param))  # [K, ds]
        # longer scale => weaker decay (larger a)
        assert torch.all(a[1] > a[0])
        assert torch.all(a[2] > a[1])

    def test_zero_init_when_disabled(self, cfg):
        cfg.init_scales_geometric = False
        m = MultiScaleMemory(cfg)
        assert torch.all(m.lambda_param == 0.0)

    def test_weight_shapes(self, cfg):
        m = MultiScaleMemory(cfg)
        K, d, ds = cfg.num_scales, cfg.d_model, cfg.d_state
        assert m.B_weight.shape == (K, ds, d)
        assert m.out_weight.shape == (K, d, ds)
        assert m.gate_weight.shape == (K, ds, d)
        assert m.gate_bias.shape == (K, ds)


class TestMemoryForward:
    def test_forward_causal_shape(self, cfg):
        m = MultiScaleMemory(cfg)
        x = torch.randn(2, 8, 64)
        out = m.forward_causal(x)
        assert out.shape == (2, 8, cfg.num_scales, 64)

    def test_mask_preserves_state(self, cfg):
        m = MultiScaleMemory(cfg)
        x = torch.randn(1, 8, 64)
        mask = torch.ones(1, 8)
        mask[:, 3:5] = 0
        out = m.forward_causal(x, mask)
        assert torch.allclose(out[:, 4, :], out[:, 2, :], atol=1e-5)

    def test_gradients_flow(self, cfg):
        m = MultiScaleMemory(cfg)
        x = torch.randn(2, 4, 64, requires_grad=True)
        m.forward_causal(x).sum().backward()
        assert x.grad is not None
        assert m.lambda_param.grad is not None
        assert m.B_weight.grad is not None
        assert m.out_weight.grad is not None


class TestMemoryStreamingVsParallel:
    """Streaming step must match the parallel scan (the core V4 invariant)."""

    def test_streaming_matches_parallel(self, cfg):
        m = MultiScaleMemory(cfg).eval()
        x = torch.randn(1, 6, 64)
        c_parallel = m.forward_causal(x)
        h = m.init_states(1)
        c_last = None
        for t in range(6):
            c_last, h = m.step(x[:, t, :], h)
        assert torch.allclose(c_last, c_parallel[:, -1, :], atol=1e-5)

    def test_streaming_matches_parallel_multi_batch(self, cfg):
        m = MultiScaleMemory(cfg).eval()
        x = torch.randn(3, 9, 64)
        c_parallel = m.forward_causal(x)
        h = m.init_states(3)
        c_last = None
        for t in range(9):
            c_last, h = m.step(x[:, t, :], h)
        assert torch.allclose(c_last, c_parallel[:, -1, :], atol=1e-5)


class TestStateCarry:
    def test_carry_matches_full_scan(self, cfg):
        """Chunked forward with explicit carry == full-sequence scan."""
        m = MultiScaleMemory(cfg).eval()
        x = torch.randn(2, 40, 64)
        C_full = m.forward_causal(x)  # [B, N, K, d]

        h = m.init_states(2)
        C_chunks = []
        for start in range(0, 40, 13):
            chunk = x[:, start:start + 13]
            C, h = m.forward_causal(chunk, states=h)
            C_chunks.append(C)
        C_carry = torch.cat(C_chunks, dim=1)
        assert torch.allclose(C_full, C_carry, atol=1e-4), (
            (C_full - C_carry).abs().max().item()
        )

    def test_step_shape(self, cfg):
        m = MultiScaleMemory(cfg)
        e = torch.randn(2, 64)
        states = m.init_states(2)
        C, new_states = m.step(e, states)
        assert C.shape == (2, cfg.num_scales, 64)
        assert new_states.shape == (cfg.num_scales, 2, cfg.d_state)

    def test_init_states_zero_and_device(self, cfg):
        m = MultiScaleMemory(cfg)
        states = m.init_states(3)
        assert states.shape == (cfg.num_scales, 3, cfg.d_state)
        assert torch.all(states == 0.0)


class TestDecayGeometry:
    def test_geometric_lambda_targets_window(self):
        for L in [8, 64, 512]:
            lam = _geometric_lambda(L)
            a = math.exp(-float(F.softplus(torch.tensor(lam))))
            horizon = 1.0 / (1.0 - a)
            assert 0.5 * L <= horizon <= 2.0 * L
