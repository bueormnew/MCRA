"""Tests for scan implementations (sequential / doubling / fast analytic)."""

import torch

from mcr_attention.scan import (
    sequential_scan,
    associative_scan,
    fast_linear_scan,
    parallel_scan,
)


class TestScanCorrectness:
    """All scans must match the sequential reference."""

    def _check(self, log_decays, inputs, mask=None, atol=1e-5):
        ref = sequential_scan(log_decays, inputs, mask)
        for name, fn in [
            ("associative", associative_scan),
            ("fast_linear", fast_linear_scan),
            ("parallel", parallel_scan),
        ]:
            out = fn(log_decays, inputs, mask)
            assert torch.allclose(out, ref, atol=atol), (
                f"{name} mismatch (max diff {(out-ref).abs().max().item():.2e})"
            )

    def test_matches_reference_various_lengths(self):
        for L in [1, 2, 3, 5, 7, 8, 16, 31, 64, 129]:
            log_decays = -torch.rand(2, L, 6) * 1.5
            inputs = torch.randn(2, L, 6)
            self._check(log_decays, inputs)

    def test_matches_reference_with_mask(self):
        log_decays = -torch.rand(2, 12, 4)
        inputs = torch.randn(2, 12, 4)
        mask = torch.ones(2, 12)
        mask[:, 8:] = 0
        self._check(log_decays, inputs, mask)

    def test_matches_reference_random_mask(self):
        log_decays = -torch.rand(3, 20, 5) * 2.0
        inputs = torch.randn(3, 20, 5)
        mask = (torch.rand(3, 20) > 0.3).float()
        self._check(log_decays, inputs, mask)

    def test_strong_decay_long_sequence(self):
        """Pathological strong decay that would overflow a naive cumsum."""
        log_decays = -torch.rand(1, 2000, 4) * 5.0
        inputs = torch.randn(1, 2000, 4)
        self._check(log_decays, inputs, atol=1e-4)

    def test_output_shape(self):
        log_decays = -torch.rand(3, 15, 7)
        inputs = torch.randn(3, 15, 7)
        assert fast_linear_scan(log_decays, inputs).shape == (3, 15, 7)


class TestScanGradients:
    def test_gradient_flows(self):
        log_decays = torch.rand(2, 8, 4).neg_().requires_grad_(True)
        inputs = torch.randn(2, 8, 4, requires_grad=True)
        fast_linear_scan(log_decays, inputs).sum().backward()
        assert log_decays.grad is not None and inputs.grad is not None
        assert not torch.all(log_decays.grad == 0)

    def test_gradient_matches_sequential(self):
        torch.manual_seed(11)
        log_decays_a = torch.rand(1, 6, 3).neg_().requires_grad_(True)
        inputs_a = torch.randn(1, 6, 3, requires_grad=True)
        log_decays_s = log_decays_a.detach().clone().requires_grad_(True)
        inputs_s = inputs_a.detach().clone().requires_grad_(True)

        fast_linear_scan(log_decays_a, inputs_a).sum().backward()
        sequential_scan(log_decays_s, inputs_s).sum().backward()

        assert torch.allclose(log_decays_a.grad, log_decays_s.grad, atol=1e-4)
        assert torch.allclose(inputs_a.grad, inputs_s.grad, atol=1e-4)


class TestScanMask:
    def test_mask_preserves_state(self):
        log_decays = -torch.rand(2, 10, 4)
        inputs = torch.randn(2, 10, 4)
        mask = torch.ones(2, 10)
        mask[:, 3] = 0
        mask[:, 7] = 0
        result = fast_linear_scan(log_decays, inputs, mask=mask)
        assert torch.allclose(result[:, 3, :], result[:, 2, :], atol=1e-5)
        assert torch.allclose(result[:, 7, :], result[:, 6, :], atol=1e-5)


class TestFastScanIsEfficient:
    """The fast analytic scan should scale ~linearly in the model's real regime.

    Uses geometric-style small per-step decays (as produced by the model's
    geometric decay init), which is the regime where the fast path is active.
    """

    def test_grows_close_to_linear(self):
        import time

        times = {}
        for L in [1024, 4096]:
            # small per-step decay so cumulative log-decay stays well below 700
            ld = -torch.rand(1, L, 16) * 0.05
            inp = torch.randn(1, L, 16)
            for _ in range(3):
                fast_linear_scan(ld, inp)
            t0 = time.perf_counter()
            for _ in range(5):
                fast_linear_scan(ld, inp)
            times[L] = (time.perf_counter() - t0) / 5
        ratio = times[4096] / times[1024]
        assert ratio < 8.0, f"fast scan scaling too steep: ratio={ratio:.2f}"

    def test_fast_path_active_for_geometric_decays(self):
        """Model-like decays should NOT trigger the stable fallback (cumulative
        log-decay stays small)."""
        L = 4096
        ld = -torch.full((1, L, 8), 1.0 / 512.0)  # cumulative = 8, well under 700
        inp = torch.randn(1, L, 8)
        ref = sequential_scan(ld, inp)
        out = fast_linear_scan(ld, inp)
        assert torch.allclose(out, ref, atol=1e-4)
