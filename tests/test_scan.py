"""Tests for associative scan implementation."""

import torch
import pytest

from mcr_attention.scan import sequential_scan, associative_scan


class TestAssociativeScan:
    """Verify parallel scan matches sequential reference and supports autograd."""

    def test_matches_sequential_no_mask(self):
        """Parallel scan produces same results as sequential scan without mask."""
        torch.manual_seed(42)
        B, L, D = 2, 16, 8
        log_decays = -torch.rand(B, L, D)  # values in (-1, 0)
        inputs = torch.randn(B, L, D)

        expected = sequential_scan(log_decays, inputs)
        result = associative_scan(log_decays, inputs)

        assert torch.allclose(result, expected, atol=1e-5), (
            f"Max diff: {(result - expected).abs().max().item()}"
        )

    def test_matches_sequential_with_mask(self):
        """Parallel scan matches sequential scan with a padding mask."""
        torch.manual_seed(123)
        B, L, D = 2, 12, 4
        log_decays = -torch.rand(B, L, D)
        inputs = torch.randn(B, L, D)
        # Mask: first 8 positions valid, last 4 padded
        mask = torch.ones(B, L)
        mask[:, 8:] = 0.0

        expected = sequential_scan(log_decays, inputs, mask=mask)
        result = associative_scan(log_decays, inputs, mask=mask)

        assert torch.allclose(result, expected, atol=1e-5), (
            f"Max diff: {(result - expected).abs().max().item()}"
        )

    def test_matches_sequential_random_mask(self):
        """Parallel scan matches sequential scan with random binary mask."""
        torch.manual_seed(7)
        B, L, D = 3, 20, 6
        log_decays = -torch.rand(B, L, D) * 2.0
        inputs = torch.randn(B, L, D)
        mask = (torch.rand(B, L) > 0.3).float()

        expected = sequential_scan(log_decays, inputs, mask=mask)
        result = associative_scan(log_decays, inputs, mask=mask)

        assert torch.allclose(result, expected, atol=1e-5), (
            f"Max diff: {(result - expected).abs().max().item()}"
        )

    def test_length_one(self):
        """Scan with a single position returns the input directly."""
        B, L, D = 2, 1, 4
        log_decays = -torch.rand(B, L, D)
        inputs = torch.randn(B, L, D)

        result = associative_scan(log_decays, inputs)
        # h_0 = b_0 (no prior state)
        assert torch.allclose(result, inputs, atol=1e-6)

    def test_power_of_two_length(self):
        """Scan works correctly for power-of-two sequence lengths."""
        torch.manual_seed(99)
        B, D = 2, 4
        for L in [2, 4, 8, 32]:
            log_decays = -torch.rand(B, L, D)
            inputs = torch.randn(B, L, D)
            expected = sequential_scan(log_decays, inputs)
            result = associative_scan(log_decays, inputs)
            assert torch.allclose(result, expected, atol=1e-5), (
                f"Failed for L={L}, max diff: {(result - expected).abs().max().item()}"
            )

    def test_non_power_of_two_length(self):
        """Scan works correctly for non-power-of-two sequence lengths."""
        torch.manual_seed(55)
        B, D = 2, 4
        for L in [3, 5, 7, 10, 13, 17]:
            log_decays = -torch.rand(B, L, D)
            inputs = torch.randn(B, L, D)
            expected = sequential_scan(log_decays, inputs)
            result = associative_scan(log_decays, inputs)
            assert torch.allclose(result, expected, atol=1e-5), (
                f"Failed for L={L}, max diff: {(result - expected).abs().max().item()}"
            )

    def test_gradient_flows(self):
        """Gradients propagate through the associative scan."""
        torch.manual_seed(0)
        B, L, D = 2, 8, 4
        # Create leaf tensors with negative values (valid log_decays)
        log_decays = torch.rand(B, L, D).neg_().requires_grad_(True)
        inputs = torch.randn(B, L, D, requires_grad=True)

        result = associative_scan(log_decays, inputs)
        loss = result.sum()
        loss.backward()

        assert log_decays.grad is not None
        assert inputs.grad is not None
        assert not torch.all(log_decays.grad == 0)
        assert not torch.all(inputs.grad == 0)

    def test_gradient_correctness(self):
        """Gradients from associative scan match those from sequential scan."""
        torch.manual_seed(11)
        B, L, D = 1, 6, 3
        # Create leaf tensors with negative values
        log_decays_a = torch.rand(B, L, D).neg_().requires_grad_(True)
        inputs_a = torch.randn(B, L, D, requires_grad=True)

        # Clone for sequential
        log_decays_s = log_decays_a.detach().clone().requires_grad_(True)
        inputs_s = inputs_a.detach().clone().requires_grad_(True)

        # Forward + backward through associative scan
        result_a = associative_scan(log_decays_a, inputs_a)
        (result_a.sum()).backward()

        # Forward + backward through sequential scan
        result_s = sequential_scan(log_decays_s, inputs_s)
        (result_s.sum()).backward()

        assert torch.allclose(log_decays_a.grad, log_decays_s.grad, atol=1e-4), (
            f"log_decays grad max diff: {(log_decays_a.grad - log_decays_s.grad).abs().max().item()}"
        )
        assert torch.allclose(inputs_a.grad, inputs_s.grad, atol=1e-4), (
            f"inputs grad max diff: {(inputs_a.grad - inputs_s.grad).abs().max().item()}"
        )

    def test_mask_preserves_state(self):
        """Masked positions preserve the previous hidden state."""
        torch.manual_seed(42)
        B, L, D = 2, 10, 4
        log_decays = -torch.rand(B, L, D)
        inputs = torch.randn(B, L, D)
        mask = torch.ones(B, L)
        # Mask out positions 3 and 7
        mask[:, 3] = 0.0
        mask[:, 7] = 0.0

        result = associative_scan(log_decays, inputs, mask=mask)

        # At masked positions, h_t should equal h_(t-1)
        assert torch.allclose(result[:, 3, :], result[:, 2, :], atol=1e-6)
        assert torch.allclose(result[:, 7, :], result[:, 6, :], atol=1e-6)

    def test_output_shape(self):
        """Output shape matches input shape [B, L, D]."""
        B, L, D = 3, 15, 7
        log_decays = -torch.rand(B, L, D)
        inputs = torch.randn(B, L, D)

        result = associative_scan(log_decays, inputs)
        assert result.shape == (B, L, D)
