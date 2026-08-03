"""Unit tests for RotaryPositionEncoding."""

import torch
import pytest

from mcr_attention.embedding import RotaryPositionEncoding


class TestRotaryPositionEncoding:
    """Tests for the RoPE module."""

    def test_output_shape(self):
        """RoPE preserves input shape."""
        rope = RotaryPositionEncoding(d_model=64, base=10000.0)
        x = torch.randn(2, 10, 64)
        out = rope(x)
        assert out.shape == x.shape

    def test_different_positions_produce_different_outputs(self):
        """Same embedding at different positions yields different outputs."""
        rope = RotaryPositionEncoding(d_model=64, base=10000.0)
        x = torch.ones(1, 5, 64)
        out = rope(x)
        # Positions 0 and 1 should produce different rotations
        assert not torch.allclose(out[:, 0, :], out[:, 1, :])

    def test_offset_matches_padded_input(self):
        """Processing with offset=k should match processing a longer sequence at position k."""
        rope = RotaryPositionEncoding(d_model=64, base=10000.0)
        x = torch.randn(1, 1, 64)

        # Process with offset=5
        out_offset = rope(x, offset=5)

        # Process a 6-token sequence and take position 5
        x_padded = torch.zeros(1, 6, 64)
        x_padded[:, 5, :] = x[:, 0, :]
        out_padded = rope(x_padded)
        out_at_pos5 = out_padded[:, 5:6, :]

        assert torch.allclose(out_offset, out_at_pos5, atol=1e-6)

    def test_zero_offset_default(self):
        """Default offset is 0, producing standard position encoding."""
        rope = RotaryPositionEncoding(d_model=64, base=10000.0)
        x = torch.randn(2, 8, 64)
        out_default = rope(x)
        out_explicit = rope(x, offset=0)
        assert torch.allclose(out_default, out_explicit)

    def test_rotation_preserves_norm(self):
        """RoPE rotation preserves the L2 norm of each pair."""
        rope = RotaryPositionEncoding(d_model=64, base=10000.0)
        x = torch.randn(2, 8, 64)
        out = rope(x)

        # Check that each pair's norm is preserved
        x_pairs = x.reshape(2, 8, 32, 2)
        out_pairs = out.reshape(2, 8, 32, 2)
        x_norms = x_pairs.norm(dim=-1)
        out_norms = out_pairs.norm(dim=-1)
        assert torch.allclose(x_norms, out_norms, atol=1e-5)

    def test_configurable_base(self):
        """Different base frequencies produce different rotations."""
        x = torch.randn(1, 4, 64)
        rope_10k = RotaryPositionEncoding(d_model=64, base=10000.0)
        rope_1k = RotaryPositionEncoding(d_model=64, base=1000.0)
        out_10k = rope_10k(x)
        out_1k = rope_1k(x)
        # Different bases should produce different outputs (except at position 0
        # where all angles are 0 for both)
        assert not torch.allclose(out_10k[:, 1:, :], out_1k[:, 1:, :])

    def test_position_zero_is_identity(self):
        """At position 0, rotation angle is 0, so output equals input."""
        rope = RotaryPositionEncoding(d_model=64, base=10000.0)
        x = torch.randn(1, 1, 64)
        out = rope(x, offset=0)
        # At position 0: cos(0)=1, sin(0)=0 → identity rotation
        assert torch.allclose(out, x, atol=1e-6)

    def test_odd_d_model_raises_error(self):
        """d_model must be even for RoPE."""
        with pytest.raises(ValueError, match="d_model must be even"):
            RotaryPositionEncoding(d_model=63)

    def test_streaming_consecutive_offsets(self):
        """Processing tokens one at a time with offsets matches batch processing."""
        rope = RotaryPositionEncoding(d_model=64, base=10000.0)
        x = torch.randn(1, 4, 64)

        # Process all 4 tokens at once
        out_batch = rope(x)

        # Process one at a time with offset
        outs = []
        for i in range(4):
            token = x[:, i:i+1, :]
            out_token = rope(token, offset=i)
            outs.append(out_token)
        out_streaming = torch.cat(outs, dim=1)

        assert torch.allclose(out_batch, out_streaming, atol=1e-6)
