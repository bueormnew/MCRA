# SPDX-License-Identifier: BUEORM-MCR-CRL-1.0
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# BUEORM MCR-Attention Community & Research License v1.0 - Non-commercial use only.
# Contact: dalusx64@gmail.com | GitHub: bueormnew
"""Embedding layers with Rotary Position Encoding for MCR-Attention."""

import torch
import torch.nn as nn

from mcr_attention.config import MCRAttentionConfig


class EmbeddingLayer(nn.Module):
    """Token embedding with Rotary Position Encoding (RoPE).

    Converts token IDs into dense embeddings and applies rotary position
    encoding for position-aware representations.

    Args:
        config: MCRAttentionConfig with vocab_size, d_model, rope_base, max_seq_len.
    """

    def __init__(self, config: MCRAttentionConfig) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)

        self.rope = RotaryPositionEncoding(
            d_model=config.d_model,
            base=config.rope_base,
            max_seq_len=config.max_seq_len,
        )

    def forward(self, token_ids: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Embed token IDs and apply RoPE.

        Args:
            token_ids: Integer token IDs of shape [B, N].
            offset: Position offset for streaming mode. Positions will be
                computed as offset, offset+1, ..., offset+N-1.

        Returns:
            Embeddings of shape [B, N, d_model] with RoPE applied.
        """
        embeddings = self.token_embedding(token_ids)  # [B, N, d_model]
        embeddings = self.rope(embeddings, offset=offset)  # [B, N, d_model]
        return embeddings


class RotaryPositionEncoding(nn.Module):
    """Rotary Position Encoding (RoPE).

    Applies rotation to pairs of embedding dimensions using sinusoidal frequencies.
    For dimension pair (2i, 2i+1), the frequency is theta_i = base^(-2i/d_model).
    For position t, the rotation angle is t * theta_i.

    Supports a position offset for streaming mode, where positions start from
    a given offset rather than zero.

    Args:
        d_model: Embedding dimension (must be even).
        base: Base frequency for computing rotation angles. Default: 10000.0.
        max_seq_len: Maximum sequence length for precomputed frequencies.
    """

    def __init__(
        self,
        d_model: int,
        base: float = 10000.0,
        max_seq_len: int = 32768,
    ) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(
                f"d_model must be even for RoPE, got {d_model}"
            )
        self.d_model = d_model
        self.base = base
        self.max_seq_len = max_seq_len

        # Precompute inverse frequencies: theta_i = base^(-2i/d_model)
        # Shape: [d_model // 2]
        inv_freq = 1.0 / (
            base ** (torch.arange(0, d_model, 2).float() / d_model)
        )
        # Register as buffer (not a parameter, but moves with device)
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Apply rotary position encoding to input embeddings.

        Args:
            x: Input tensor of shape [B, N, d_model].
            offset: Position offset for streaming mode. Positions will be
                computed as offset, offset+1, ..., offset+N-1.

        Returns:
            Tensor of same shape with RoPE applied.
        """
        _, seq_len, _ = x.shape

        # Compute position indices: [offset, offset+1, ..., offset+N-1]
        positions = torch.arange(
            offset, offset + seq_len, device=x.device, dtype=self.inv_freq.dtype
        )

        # Compute angles: positions outer product with frequencies
        # Shape: [N, d_model // 2]
        angles = positions.unsqueeze(1) * self.inv_freq.unsqueeze(0)

        # Compute cos and sin for rotation
        # Shape: [N, d_model // 2]
        cos_angles = torch.cos(angles)
        sin_angles = torch.sin(angles)

        # Apply rotation to pairs of dimensions
        # Split x into pairs: x_even (2i) and x_odd (2i+1)
        x_even = x[..., 0::2]  # [B, N, d_model // 2]
        x_odd = x[..., 1::2]  # [B, N, d_model // 2]

        # Rotation: [cos(θ), -sin(θ); sin(θ), cos(θ)] applied to [x_even, x_odd]
        # x_even_new = x_even * cos(θ) - x_odd * sin(θ)
        # x_odd_new  = x_even * sin(θ) + x_odd * cos(θ)
        x_even_rot = x_even * cos_angles - x_odd * sin_angles
        x_odd_rot = x_even * sin_angles + x_odd * cos_angles

        # Interleave back: [x_even_0, x_odd_0, x_even_1, x_odd_1, ...]
        out = torch.stack([x_even_rot, x_odd_rot], dim=-1)
        out = out.reshape(x.shape)

        return out
