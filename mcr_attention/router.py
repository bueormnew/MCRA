# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Attention Router for MCR-Attention V4.0.

A **1-query x K-key** attention that combines the K multi-scale memory vectors
into a single context vector. Applied independently at every sequence position
during parallel training and at the current token during streaming — identical
math in both modes.

The query is formed from the concatenation of the longest-scale memory ``c_K``
and the current representation ``x``. The router returns only the attention
output ``z`` (after the output projection); residual connection and dropout are
owned by the parent block so that blocks stack cleanly (pre-norm).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mcr_attention.config import MCRConfig


class AttentionRouter(nn.Module):
    """1-query attention over K memory vectors.

    Input (parallel):  ``C [B, N, K, d]`` memory, ``q [B, N, d]`` query.
    Input (streaming): ``C [B, K, d]`` memory, ``q [B, d]`` query.
    Output:            ``z [B, N, d]`` / ``z [B, d]`` attention output.
    """

    def __init__(self, config: MCRConfig) -> None:
        super().__init__()
        d = config.d_model
        self.W_q = nn.Linear(2 * d, d, bias=True)  # query from [c_K || x]
        self.W_k = nn.Linear(d, d, bias=False)
        self.W_v = nn.Linear(d, d, bias=False)
        self.W_o = nn.Linear(d, d, bias=False)
        self.scale = 1.0 / math.sqrt(d)
        self.d_k = d

    def forward_causal(self, C: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Per-position 1xK attention.

        Args:
            C: ``[B, N, K, d]`` memory matrix.
            q: ``[B, N, d]`` query representation at each position.

        Returns:
            ``z [B, N, d]``.
        """
        c_K = C[:, :, -1, :]  # [B, N, d] longest-scale memory
        q_in = torch.cat([c_K, q], dim=-1)  # [B, N, 2d]
        Q = self.W_q(q_in)  # [B, N, d]
        Kk = self.W_k(C)  # [B, N, K, d]
        Vv = self.W_v(C)  # [B, N, K, d]

        # scores[b,n,k] = sum_d Q[b,n,d] * Kk[b,n,k,d]
        scores = torch.einsum("bnkd,bnd->bnk", Kk, Q) * self.scale  # [B, N, K]
        alpha = F.softmax(scores, dim=-1)  # [B, N, K]
        ctx = torch.einsum("bnkd,bnk->bnd", Vv, alpha)  # [B, N, d]
        return self.W_o(ctx)  # [B, N, d]

    def step(self, C: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Streaming 1xK attention for the current token.

        Args:
            C: ``[B, K, d]`` current memory matrix.
            q: ``[B, d]`` current representation.

        Returns:
            ``z [B, d]``.
        """
        c_K = C[:, -1, :]  # [B, d]
        q_in = torch.cat([c_K, q], dim=-1)  # [B, 2d]
        Q = self.W_q(q_in).unsqueeze(1)  # [B, 1, d]
        Kk = self.W_k(C)  # [B, K, d]
        Vv = self.W_v(C)  # [B, K, d]
        scores = torch.bmm(Kk, Q.transpose(1, 2)).squeeze(2) * self.scale  # [B, K]
        alpha = F.softmax(scores, dim=-1)  # [B, K]
        ctx = torch.bmm(alpha.unsqueeze(1), Vv).squeeze(1)  # [B, d]
        return self.W_o(ctx)  # [B, d]
