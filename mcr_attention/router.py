# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Attention Router for MCR-Attention V3.0.

A **1-query x K-key** attention that combines the K multi-scale memory vectors
into a single context vector. Applied independently at every sequence position
during parallel training and at the current token during streaming — identical
math in both modes.

The query is formed from the concatenation of the longest-scale memory ``c_K``
and the current representation ``x``. The router returns only the attention
output ``z`` (after the output projection); residual connection and dropout are
owned by the parent block so that blocks stack cleanly (pre-norm).

Memory-efficient forward: instead of materializing ``Kk [B,N,K,d]`` and
``Vv [B,N,K,d]`` (235 MiB each for B=8,N=2048,K=8,d=448), loops over K scales
with ``[B,N,d]`` slices — ~30 MiB per iteration, ~400 MiB saving per block.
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
        """Per-position 1xK attention — memory-efficient K-loop.

        Args:
            C: ``[B, N, K, d]`` memory matrix.
            q: ``[B, N, d]`` query representation at each position.

        Returns:
            ``z [B, N, d]``.
        """
        B, N, K, d = C.shape
        c_K = C[:, :, -1, :]  # [B, N, d] longest-scale memory (view)
        q_in = torch.cat([c_K, q], dim=-1)  # [B, N, 2d]
        Q = self.W_q(q_in)  # [B, N, d]  ~ 29 MiB for B=8,N=2048,d=448 fp16

        # Compute scores per scale sequentially to avoid [B,N,K,d] intermediates.
        # scores [B,N,K] is tiny (~0.5 MiB).
        scores = torch.empty(B, N, K, device=C.device, dtype=C.dtype)
        for k in range(K):
            Ck = C[:, :, k, :]  # [B,N,d] view
            Kk = self.W_k(Ck)  # [B,N,d] ~29 MiB temp, freed each iter
            # dot: sum_d Q * Kk
            scores[:, :, k] = (Q * Kk).sum(dim=-1) * self.scale

        alpha = F.softmax(scores, dim=-1)  # [B, N, K]

        # Weighted sum of V's — also per-scale to avoid materializing Vv[K].
        ctx = torch.zeros(B, N, d, device=C.device, dtype=C.dtype)
        for k in range(K):
            Ck = C[:, :, k, :]
            Vv = self.W_v(Ck)  # [B,N,d]
            # alpha[:,:,k] [B,N] -> [B,N,1] broadcast
            # Use in-place add to keep peak low.
            ctx.add_(alpha[:, :, k].unsqueeze(-1) * Vv)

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
