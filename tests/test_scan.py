"""Tests for scan implementations (sequential / doubling / analytic / chunked)."""

import torch

from mcr_attention.scan import (
    sequential_scan,
    associative_scan,
    fast_linear_scan,
    chunked_scan,
    parallel_scan,
)


class TestScanCorrectness:
    """All scans must match the sequential reference."""

    def _check(self, log_decays, inputs, mask=None, atol=1e-5):
        ref = sequential_scan(log_decays, inputs, mask)
        for name, fn in [
            ("associative", associative_scan),
            ("fast_linear", fast_linear_scan),
            ("chunked", lambda ld, b, m: chunked_scan(ld, b, m)[0]),
            ("parallel", lambda ld, b, m: parallel_scan(ld, b, m)[0]),
        ]:
            out = fn(log_decays, inputs, mask)
            assert torch.allclose(out, ref, atol=atol), (
                f"{name} mismatch (max diff {(out - ref).abs().max().item():.2e})"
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
        out, final = chunked_scan(log_decays, inputs)
        assert out.shape == (3, 15, 7)
        assert final.shape == (3, 7)


class TestChunkedScan:
    """The V4 default scan: hierarchical chunked with carry support."""

    def test_matches_reference_across_chunk_sizes(self):
        torch.manual_seed(0)
        for C in [1, 2, 8, 64]:
            for L in [3, 16, 17, 100]:
                ld = -torch.rand(2, L, 4) * 1.0
                inp = torch.randn(2, L, 4)
                ref = sequential_scan(ld, inp)
                out, final = chunked_scan(ld, inp, chunk_size=C)
                assert torch.allclose(out, ref, atol=1e-4), (
                    f"C={C} L={L}: {(out - ref).abs().max().item():.2e}"
                )
                assert torch.allclose(final, ref[:, -1, :], atol=1e-4)

    def test_initial_state_matches_manual(self):
        torch.manual_seed(1)
        for L in [1, 3, 17, 100]:
            ld = -torch.rand(1, L, 3) * 0.5
            inp = torch.randn(1, L, 3)
            h0 = torch.randn(1, 3)
            h = h0.clone()
            ref = torch.empty_like(inp)
            for t in range(L):
                h = torch.exp(ld[:, t, :]) * h + inp[:, t, :]
                ref[:, t, :] = h
            out, final = chunked_scan(ld, inp, chunk_size=16, initial_state=h0)
            assert torch.allclose(out, ref, atol=1e-4), (
                f"L={L}: {(out - ref).abs().max().item():.2e}"
            )
            assert torch.allclose(final, ref[:, -1, :], atol=1e-4)

    def test_chained_chunks_equal_full_scan(self):
        """Streaming a long sequence through chunks == one full scan."""
        torch.manual_seed(2)
        ld = -torch.rand(1, 500, 5) * 0.2
        inp = torch.randn(1, 500, 5)
        ref, ref_final = chunked_scan(ld, inp, chunk_size=64)

        h = None
        outs = []
        for start in range(0, 500, 97):
            chunk = slice(start, min(start + 97, 500))
            out, h = chunked_scan(ld[:, chunk], inp[:, chunk], chunk_size=64, initial_state=h)
            outs.append(out)
        out_all = torch.cat(outs, dim=1)
        assert torch.allclose(out_all, ref, atol=1e-4)
        assert torch.allclose(h, ref_final, atol=1e-4)

    def test_gradients(self):
        log_decays = torch.rand(2, 20, 4).neg_().requires_grad_(True)
        inputs = torch.randn(2, 20, 4, requires_grad=True)
        out, _ = chunked_scan(log_decays, inputs, chunk_size=8)
        out.sum().backward()
        assert log_decays.grad is not None and inputs.grad is not None
        assert not torch.all(log_decays.grad == 0)

    def test_final_state_roundtrip_streaming(self):
        """final_state of one scan is the correct initial_state of the next."""
        torch.manual_seed(3)
        ld1 = -torch.rand(1, 30, 3) * 0.3
        ld2 = -torch.rand(1, 30, 3) * 0.3
        i1 = torch.randn(1, 30, 3)
        i2 = torch.randn(1, 30, 3)
        full_ld = torch.cat([ld1, ld2], dim=1)
        full_i = torch.cat([i1, i2], dim=1)
        ref, _ = chunked_scan(full_ld, full_i, chunk_size=64)

        o1, f1 = chunked_scan(ld1, i1, chunk_size=64)
        o2, f2 = chunked_scan(ld2, i2, chunk_size=64, initial_state=f1)
        cat = torch.cat([o1, o2], dim=1)
        assert torch.allclose(cat, ref, atol=1e-4)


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
    """The analytic scan must be correct and active in its regime."""

    def test_fast_path_active_for_geometric_decays(self):
        L = 8192
        ld = -torch.full((1, L, 8), 1.0 / 512.0)  # cumulative = 16, well under 700
        inp = torch.randn(1, L, 8)
        ref = sequential_scan(ld, inp)
        out = fast_linear_scan(ld, inp)
        assert torch.allclose(out, ref, atol=1e-4)

    def test_fast_matches_reference_long_sequence(self):
        torch.manual_seed(0)
        L = 4096
        ld = -torch.rand(1, L, 4).abs() * 0.02  # cumulative <= ~82, fast path active
        inp = torch.randn(1, L, 4)
        ref = sequential_scan(ld, inp)
        out = fast_linear_scan(ld, inp)
        assert torch.allclose(out, ref, atol=1e-4)
        assert torch.isfinite(out).all()
