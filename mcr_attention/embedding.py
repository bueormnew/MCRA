# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Embedding layers with Rotary Position Encoding for MCR-Attention."""

from __future__ import annotations

import torch
import torch.nn as nn

from mcr_attention.config import MCRConfig


class EmbeddingLayer(nn.Module):
    """Token embedding with optional Rotary Position Encoding (RoPE)."""

    def __init__(self, config: MCRConfig) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        self.use_rope = config.use_rope
        self.rope = RotaryPositionEncoding(
            d_model=config.d_model,
            base=config.rope_base,
            max_seq_len=config.max_seq_len,
        )

    def forward(self, token_ids: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Embed token IDs and (optionally) apply RoPE.

        Args:
            token_ids: ``[B, N]`` integer token IDs.
            offset: Position offset for streaming (positions = offset..offset+N-1).

        Returns:
            ``[B, N, d_model]`` embeddings.
        """
        embeddings = self.token_embedding(token_ids)
        if self.use_rope:
            embeddings = self.rope(embeddings, offset=offset)
        return embeddings


class RotaryPositionEncoding(nn.Module):
    """Rotary Position Encoding (RoPE) over consecutive dimension pairs.

    For pair ``(2i, 2i+1)`` the frequency is ``theta_i = base^(-2i/d_model)``
    and the rotation angle at position ``t`` is ``t * theta_i``. Supports a
    position ``offset`` for streaming.
    """

    def __init__(self, d_model: int, base: float = 10000.0, max_seq_len: int = 32768) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even for RoPE, got {d_model}")
        self.d_model = d_model
        self.base = base
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, d_model, 2).float() / d_model))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        _, seq_len, _ = x.shape
        positions = torch.arange(offset, offset + seq_len, device=x.device, dtype=self.inv_freq.dtype)
        angles = positions.unsqueeze(1) * self.inv_freq.unsqueeze(0)  # [N, d/2]
        cos_angles = torch.cos(angles)
        sin_angles = torch.sin(angles)

        x_even = x[..., 0::2]  # [B, N, d/2]
        x_odd = x[..., 1::2]
        x_even_rot = x_even * cos_angles - x_odd * sin_angles
        x_odd_rot = x_even * sin_angles + x_odd * cos_angles
        out = torch.stack([x_even_rot, x_odd_rot], dim=-1)
        return out.reshape(x.shape)
