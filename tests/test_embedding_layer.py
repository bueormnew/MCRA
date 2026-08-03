"""Unit tests for EmbeddingLayer."""

import torch
import pytest

from mcr_attention.config import MCRAttentionConfig
from mcr_attention.embedding import EmbeddingLayer


@pytest.fixture
def config():
    """Small config for testing EmbeddingLayer."""
    return MCRAttentionConfig(
        vocab_size=256,
        d_model=64,
        d_state=32,
        num_scales=3,
        scale_min=4,
        scale_factor=2,
        dropout=0.0,
        use_input_gate=True,
        mlp_hidden=128,
        max_seq_len=64,
    )


class TestEmbeddingLayer:
    """Tests for the EmbeddingLayer module."""

    def test_output_shape(self, config):
        """Forward produces [B, N, d_model] output."""
        layer = EmbeddingLayer(config)
        token_ids = torch.randint(0, config.vocab_size, (2, 10))
        out = layer(token_ids)
        assert out.shape == (2, 10, config.d_model)

    def test_output_shape_various_sizes(self, config):
        """Output shape is correct for different batch and sequence sizes."""
        layer = EmbeddingLayer(config)
        for B, N in [(1, 1), (4, 16), (2, 32)]:
            token_ids = torch.randint(0, config.vocab_size, (B, N))
            out = layer(token_ids)
            assert out.shape == (B, N, config.d_model)

    def test_embedding_initialization_std(self, config):
        """Token embedding weights are initialized from normal(0, 0.02)."""
        layer = EmbeddingLayer(config)
        weight = layer.token_embedding.weight.data
        # With enough parameters, mean should be near 0 and std near 0.02
        assert abs(weight.mean().item()) < 0.01
        assert abs(weight.std().item() - 0.02) < 0.01

    def test_rope_applied(self, config):
        """RoPE changes embeddings at different positions."""
        layer = EmbeddingLayer(config)
        # Use same token at every position
        token_ids = torch.zeros(1, 5, dtype=torch.long)
        out = layer(token_ids)
        # Position 0 vs position 1 should differ due to RoPE
        assert not torch.allclose(out[:, 0, :], out[:, 1, :])

    def test_offset_matches_batch_positions(self, config):
        """Processing with offset matches corresponding positions in a batch."""
        layer = EmbeddingLayer(config)
        token_ids = torch.randint(0, config.vocab_size, (1, 8))

        # Process full sequence
        out_full = layer(token_ids)

        # Process last 3 tokens with offset=5
        out_offset = layer(token_ids[:, 5:], offset=5)

        assert torch.allclose(out_full[:, 5:, :], out_offset, atol=1e-6)

    def test_offset_streaming(self, config):
        """Token-by-token processing with offsets matches batch processing."""
        layer = EmbeddingLayer(config)
        token_ids = torch.randint(0, config.vocab_size, (1, 4))

        # Process all tokens at once
        out_batch = layer(token_ids)

        # Process one at a time with offset
        outs = []
        for i in range(4):
            out_token = layer(token_ids[:, i:i+1], offset=i)
            outs.append(out_token)
        out_streaming = torch.cat(outs, dim=1)

        assert torch.allclose(out_batch, out_streaming, atol=1e-6)

    def test_different_tokens_produce_different_embeddings(self, config):
        """Different token IDs produce different output embeddings."""
        layer = EmbeddingLayer(config)
        token_ids_a = torch.tensor([[0, 1, 2]])
        token_ids_b = torch.tensor([[3, 4, 5]])
        out_a = layer(token_ids_a)
        out_b = layer(token_ids_b)
        assert not torch.allclose(out_a, out_b)

    def test_output_dtype_is_float(self, config):
        """Output tensor has float dtype."""
        layer = EmbeddingLayer(config)
        token_ids = torch.randint(0, config.vocab_size, (2, 4))
        out = layer(token_ids)
        assert out.dtype == torch.float32
