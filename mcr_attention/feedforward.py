# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Position-wise feed-forward networks for MCR-Attention V4.0.

Both variants are O(N) to train (applied independently at every position) and
O(1) per token to stream — keeping the model's linear-cost philosophy.

V4 speedup: the SwiGLU gate and up projections are **fused into a single
``[2*hidden, d_model]`` linear** (``w_gu``), halving the number of GEMMs
compared to the V3 two-projection implementation. The math is identical
(``silu(g) * u`` after splitting the output).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mcr_attention.config import MCRConfig


class SwiGLU(nn.Module):
    """Fused SwiGLU feed-forward: ``drop(W_down(silu(g) * u))``.

    ``g, u = W_gu(x).chunk(2)`` — one fused ``[2h, d]`` projection instead of
    the classic two separate ``[h, d]`` projections (V3-style).
    """

    def __init__(self, config: MCRConfig) -> None:
        super().__init__()
        d = config.d_model
        h = config.resolved_ffn_hidden
        self.w_gu = nn.Linear(d, 2 * h, bias=False)
        self.w_down = nn.Linear(h, d, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gu(x).chunk(2, dim=-1)
        return self.dropout(self.w_down(F.silu(g) * u))


class GELUFFN(nn.Module):
    """Classic two-layer GELU MLP feed-forward."""

    def __init__(self, config: MCRConfig) -> None:
        super().__init__()
        h = config.resolved_ffn_hidden
        self.fc1 = nn.Linear(config.d_model, h)
        self.fc2 = nn.Linear(h, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


def build_ffn(config: MCRConfig) -> nn.Module:
    """Factory: select the feed-forward block from ``config.ffn_type``."""
    if config.ffn_type == "swiglu":
        return SwiGLU(config)
    return GELUFFN(config)
