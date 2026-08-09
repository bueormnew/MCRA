# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Position-wise feed-forward networks for MCR-Attention V3.0.

Both variants are O(N) to train (applied independently at every position) and
O(1) per token to stream — keeping the model's linear-cost philosophy.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mcr_attention.config import MCRConfig


class SwiGLU(nn.Module):
    """SwiGLU feed-forward: ``drop(W_down(silu(W_gate x) * W_up x))``.

    Three projections of size ``hidden`` (the standard Llama-style GLU MLP).
    """

    def __init__(self, config: MCRConfig) -> None:
        super().__init__()
        d = config.d_model
        h = config.resolved_ffn_hidden
        self.w_gate = nn.Linear(d, h, bias=False)
        self.w_up = nn.Linear(d, h, bias=False)
        self.w_down = nn.Linear(h, d, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.dropout(self.w_down(x))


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
