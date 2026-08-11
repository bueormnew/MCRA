"""Tests for the optional Triton scan kernel.

The kernel is *blind* (written without a GPU): these tests pin its contract.
* Without Triton / CUDA: the module imports cleanly and
  :func:`triton_chunked_scan` returns ``None`` (the model falls back to the
  torch scan — exercised by the rest of the suite on CPU).
* With Triton + CUDA: output must match the torch reference scan exactly.
"""

import torch
import pytest

from mcr_attention import triton_scan


class TestModuleContract:
    def test_module_imports(self):
        assert hasattr(triton_scan, "triton_chunked_scan")
        assert triton_scan._HAS_TRITON is (triton_scan.triton is not None)

    def test_cpu_returns_none(self):
        """On CPU the Triton path must not run — caller falls back."""
        ld = -torch.rand(2, 16, 4)
        inp = torch.randn(2, 16, 4)
        assert triton_scan.triton_chunked_scan(ld, inp) is None

    def test_no_triton_returns_none(self):
        if triton_scan._HAS_TRITON:
            pytest.skip("triton installed — nothing to exercise")
        ld = torch.zeros(1, 4, 2)
        inp = torch.zeros(1, 4, 2)
        assert triton_scan.triton_chunked_scan(ld, inp) is None


@pytest.mark.skipif(
    not triton_scan._HAS_TRITON or not torch.cuda.is_available(),
    reason="requires triton and a CUDA device",
)
class TestTritonVsTorch:
    """Correctness of the Triton scan vs the torch reference (on CUDA)."""

    def _check(self, log_decays, inputs, mask=None, initial_state=None,
               chunk_size=32, atol=1e-4):
        from mcr_attention.scan import chunked_scan

        ref, ref_final = chunked_scan(
            log_decays, inputs, mask, chunk_size=chunk_size, initial_state=initial_state
        )
        out, final = triton_scan.triton_chunked_scan(
            log_decays, inputs, mask, chunk_size=chunk_size, initial_state=initial_state
        )
        assert out is not None, "triton path should have run on CUDA"
        assert torch.allclose(out, ref, atol=atol), (
            f"hiddens mismatch: {(out - ref).abs().max().item():.2e}"
        )
        assert torch.allclose(final, ref_final, atol=atol), (
            f"final mismatch: {(final - ref_final).abs().max().item():.2e}"
        )

    def test_matches_reference(self):
        for L, C in [(3, 32), (32, 32), (100, 32), (100, 64), (257, 64)]:
            ld = -torch.rand(2, L, 8, device="cuda") * 0.3
            inp = torch.randn(2, L, 8, device="cuda")
            self._check(ld, inp, chunk_size=C)

    def test_with_mask(self):
        ld = -torch.rand(2, 50, 6, device="cuda") * 0.2
        inp = torch.randn(2, 50, 6, device="cuda")
        mask = torch.ones(2, 50, device="cuda")
        mask[:, 30:] = 0
        self._check(ld, inp, mask=mask, chunk_size=16)

    def test_with_initial_state(self):
        ld = -torch.rand(1, 120, 5, device="cuda") * 0.2
        inp = torch.randn(1, 120, 5, device="cuda")
        h0 = torch.randn(1, 5, device="cuda")
        self._check(ld, inp, initial_state=h0, chunk_size=32)

    def test_unsafe_range_falls_back(self):
        """Pathologically strong decay must return None (torch fallback)."""
        ld = -torch.rand(2, 100, 4, device="cuda") * 5.0
        inp = torch.randn(2, 100, 4, device="cuda")
        assert triton_scan.triton_chunked_scan(ld, inp, chunk_size=64) is None
