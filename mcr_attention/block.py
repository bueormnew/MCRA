# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""A single MCR-Attention V3.0 block (pre-norm residual block).

Structure::

    x = x + Dropout( Router( Memory( Norm1(x) ) ) )   # multi-scale memory + router
    x = x + Dropout( FFN( Norm2(x) ) )                # position-wise non-linearity

The memory sublayer and the FFN are both linear-cost (O(N) parallel / O(1)
per token streaming). Pre-norm + residuals let many blocks stack stably.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from mcr_attention.config import MCRConfig
from mcr_attention.feedforward import build_ffn
from mcr_attention.memory import MultiScaleMemory
from mcr_attention.norm import RMSNorm
from mcr_attention.router import AttentionRouter


class MCRBlock(nn.Module):
    """One stacked block: multi-scale memory + attention router + feed-forward."""

    def __init__(self, config: MCRConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.memory = MultiScaleMemory(config)
        self.router = AttentionRouter(config)
        self.norm2 = RMSNorm(config.d_model)
        self.ffn = build_ffn(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward_causal(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Parallel forward over the full sequence.

        Args:
            x: ``[B, N, d_model]``.
            mask: ``[B, N]`` optional binary mask.

        Returns:
            ``[B, N, d_model]``.
        """
        m = self.norm1(x)
        C = self.memory.forward_causal(m, mask)  # [B, N, K, d]
        x = x + self.dropout(self.router.forward_causal(C, m))  # residual
        f = self.norm2(x)
        x = x + self.dropout(self.ffn(f))  # residual
        return x

    def step(self, x_t: torch.Tensor, states: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Streaming forward for a single token.

        Args:
            x_t: ``[B, d_model]``.
            states: list of K previous hidden states for this block.

        Returns:
            (``x_t [B, d_model]`` updated, new ``states`` list).
        """
        m = self.norm1(x_t)
        C, new_states = self.memory.step(m, states)  # [B, K, d], list
        x_t = x_t + self.dropout(self.router.step(C, m))
        f = self.norm2(x_t)
        x_t = x_t + self.dropout(self.ffn(f))
        return x_t, new_states

    def init_states(self, batch_size: int) -> list[torch.Tensor]:
        return self.memory.init_states(batch_size)
