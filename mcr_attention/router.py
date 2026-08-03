# SPDX-License-Identifier: BUEORM-MCR-CRL-1.0
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# BUEORM MCR-Attention Community & Research License v1.0 - Non-commercial use only.
# Contact: dalusx64@gmail.com | GitHub: bueormnew
"""Attention Router module for MCR-Attention.

Implements 1×K attention over compressed memory vectors, combining
multi-scale recurrent memories into a single context-enriched representation.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mcr_attention.config import MCRAttentionConfig
from mcr_attention.norm import RMSNorm


class AttentionRouter(nn.Module):
    """Computes 1-query attention over K memory vectors.

    The router constructs a single query from the concatenation of the
    last-scale memory (c_K) and the last token embedding (e_N), then
    attends over all K memory vectors to produce a context-enriched
    representation with a residual connection and RMSNorm.

    Input:  C [B, K, d_model] — memory matrix
            e_N [B, d_model] — last token embedding
    Output: y [B, d_model] — context-enriched representation
    """

    def __init__(self, config: MCRAttentionConfig) -> None:
        super().__init__()
        d_model = config.d_model

        # Query projection: input is [c_K || e_N] of size 2*d_model
        self.W_q = nn.Linear(2 * d_model, d_model, bias=True)

        # Key projection applied to C
        self.W_k = nn.Linear(d_model, d_model, bias=False)

        # Value projection applied to C
        self.W_v = nn.Linear(d_model, d_model, bias=False)

        # Output projection
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        # Dropout for residual path
        self.dropout = nn.Dropout(config.dropout)

        # RMSNorm for post-residual normalization
        self.norm = RMSNorm(d_model)

        # Store scaling factor
        self.d_k = d_model

    def forward(self, C: torch.Tensor, e_N: torch.Tensor) -> torch.Tensor:
        """Compute 1×K attention over memory matrix.

        Args:
            C: Memory matrix of shape [B, K, d_model].
            e_N: Last token embedding of shape [B, d_model].

        Returns:
            Context-enriched representation y of shape [B, d_model].
        """
        # Extract last-scale memory c_K (the last row of C)
        c_K = C[:, -1, :]  # [B, d_model]

        # Construct query input by concatenating c_K and e_N
        q_input = torch.cat([c_K, e_N], dim=-1)  # [B, 2*d_model]

        # Project to query: q = W_q @ [c_K || e_N] + b_q
        q = self.W_q(q_input)  # [B, d_model]
        q = q.unsqueeze(1)  # [B, 1, d_model]

        # Compute keys and values from memory matrix C
        K_a = self.W_k(C)  # [B, K, d_model]
        V_a = self.W_v(C)  # [B, K, d_model]

        # Scaled dot-product attention: α = softmax(q @ K_a^T / √d_k)
        scores = torch.matmul(q, K_a.transpose(-2, -1)) / math.sqrt(self.d_k)  # [B, 1, K]
        alpha = F.softmax(scores, dim=-1)  # [B, 1, K]

        # Weighted combination of values
        context = torch.matmul(alpha, V_a)  # [B, 1, d_model]
        context = context.squeeze(1)  # [B, d_model]

        # Output projection
        z = self.W_o(context)  # [B, d_model]

        # Residual connection + Dropout + RMSNorm
        z = self.dropout(z)
        y = self.norm(e_N + z)  # [B, d_model]

        return y
