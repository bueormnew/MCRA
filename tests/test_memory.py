"""Tests for the V3 RecurrentScale and MultiScaleMemory modules."""

import torch
import torch.nn.functional as F
import pytest

from mcr_attention.config import MCRConfig
from mcr_attention.memory import RecurrentScale, MultiScaleMemory, _geometric_lambda


@pytest.fixture
def cfg():
    return MCRConfig(
        vocab_size=256, d_model=64, d_state=32, num_scales=3, num_layers=1,
        scale_min=8, scale_factor=2, dropout=0.0, use_input_gate=True,
        mlp_hidden=0, ffn_hidden=0, max_seq_len=64,
    )


class TestRecurrentScaleInit:
    def test_geometric_init_differs_per_scale(self, cfg):
        s_short = RecurrentScale(cfg, scale_length=8, geometric_init=True)
        s_long = RecurrentScale(cfg, scale_length=128, geometric_init=True)
        a_short = torch.exp(-F.softplus(s_short.lambda_param))
        a_long = torch.exp(-F.softplus(s_long.lambda_param))
        assert torch.all(a_long > a_short)  # longer scale => weaker decay

    def test_zero_init_when_disabled(self, cfg):
        s = RecurrentScale(cfg, scale_length=8, geometric_init=False)
        assert torch.all(s.lambda_param == 0.0)

    def test_projections(self, cfg):
        s = RecurrentScale(cfg, scale_length=8, geometric_init=True)
        assert s.B_matrix.in_features == 64 and s.B_matrix.out_features == 32
        assert s.out_proj.in_features == 32 and s.out_proj.out_features == 64
        assert hasattr(s, "gate_proj")


class TestRecurrentScaleForward:
    def test_forward_causal_shape(self, cfg):
        s = RecurrentScale(cfg, scale_length=8, geometric_init=True)
        x = torch.randn(2, 8, 64)
        assert s.forward_causal(x).shape == (2, 8, 64)

    def test_mask_preserves_state(self, cfg):
        s = RecurrentScale(cfg, scale_length=8, geometric_init=True)
        x = torch.randn(1, 8, 64)
        mask = torch.ones(1, 8)
        mask[:, 3:5] = 0
        out = s.forward_causal(x, mask)
        # masked position keeps previous state
        assert torch.allclose(out[:, 4, :], out[:, 2, :], atol=1e-5)

    def test_gradients_flow(self, cfg):
        s = RecurrentScale(cfg, scale_length=4, geometric_init=True)
        x = torch.randn(2, 4, 64, requires_grad=True)
        s.forward_causal(x).sum().backward()
        assert x.grad is not None
        assert s.lambda_param.grad is not None
        assert s.B_matrix.weight.grad is not None


class TestRecurrentScaleStreamingVsParallel:
    """Streaming step must match the parallel scan (the core V3 invariant)."""

    def test_streaming_matches_parallel(self, cfg):
        s = RecurrentScale(cfg, scale_length=4, geometric_init=True)
        s.eval()
        x = torch.randn(1, 6, 64)
        c_parallel = s.forward_causal(x)
        h = torch.zeros(1, 32)
        c_last = None
        for t in range(6):
            c_last, h = s.step(x[:, t, :], h)
        assert torch.allclose(c_last, c_parallel[:, -1, :], atol=1e-5)


class TestMultiScaleMemory:
    def test_forward_causal_shape(self, cfg):
        m = MultiScaleMemory(cfg)
        x = torch.randn(2, 8, 64)
        out = m.forward_causal(x)
        assert out.shape == (2, 8, cfg.num_scales, 64)

    def test_step_shape(self, cfg):
        m = MultiScaleMemory(cfg)
        e = torch.randn(2, 64)
        states = m.init_states(2)
        C, new_states = m.step(e, states)
        assert C.shape == (2, cfg.num_scales, 64)
        assert len(new_states) == cfg.num_scales
        assert new_states[0].shape == (2, cfg.d_state)

    def test_init_states_zero_and_device(self, cfg):
        m = MultiScaleMemory(cfg)
        states = m.init_states(3)
        assert len(states) == cfg.num_scales
        for s in states:
            assert s.shape == (3, cfg.d_state)
            assert torch.all(s == 0.0)


class TestDecayGeometry:
    def test_geometric_lambda_targets_window(self):
        import math as _math
        for L in [8, 64, 512]:
            lam = _geometric_lambda(L)
            a = _math.exp(-float(F.softplus(torch.tensor(lam))))
            # effective horizon ~ 1/(1-a) should be ~ L
            horizon = 1.0 / (1.0 - a)
            assert 0.5 * L <= horizon <= 2.0 * L
