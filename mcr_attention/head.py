# SPDX-License-Identifier: BUEORM-MCR-CRL-1.0
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# BUEORM MCR-Attention Community & Research License v1.0 - Non-commercial use only.
# Contact: dalusx64@gmail.com | GitHub: bueormnew
"""Language head module for MCR-Attention V2.0."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from mcr_attention.config import MCRAttentionConfig


class LanguageHead(nn.Module):
    """Final MLP projection from context vector to vocabulary logits.

    Computes:
        u = GELU(W_1 @ y + b_1)       — hidden layer
        logits = W_2 @ u + b_2         — output projection (NO softmax)

    When tie_embeddings is enabled and embed_weight is provided,
    W_2 is replaced by the embedding weight matrix. This requires
    mlp_hidden == d_model for dimensional compatibility.

    Input:  y [B, d_model]
    Output: logits [B, vocab_size] — raw logits, NO softmax
    """

    def __init__(
        self,
        config: MCRAttentionConfig,
        embed_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()

        self.config = config
        self.tie_embeddings = config.tie_embeddings

        # Hidden layer: W_1 [mlp_hidden, d_model], b_1 [mlp_hidden]
        self.hidden = nn.Linear(config.d_model, config.mlp_hidden)

        # Output layer: W_2 [vocab_size, mlp_hidden], b_2 [vocab_size]
        # Determine if embedding tying is possible
        can_tie = (
            self.tie_embeddings
            and embed_weight is not None
            and config.mlp_hidden == config.d_model
        )

        if can_tie:
            # Use embedding weight as W_2 (shape [vocab_size, d_model])
            # F.linear(u, W_2) computes u @ W_2.T, which gives [B, vocab_size]
            # since W_2 is [vocab_size, d_model] and u is [B, d_model] (mlp_hidden == d_model)
            self.output_weight = embed_weight  # shared reference, not a copy
            self.output_bias = nn.Parameter(torch.zeros(config.vocab_size))
            self._tied = True
        else:
            # Separate output projection
            self.output = nn.Linear(config.mlp_hidden, config.vocab_size)
            self._tied = False

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """Compute vocabulary logits from context vector.

        Args:
            y: Context vector of shape [B, d_model].

        Returns:
            Raw logits of shape [B, vocab_size]. No softmax applied.
        """
        # Hidden layer with GELU activation
        u = F.gelu(self.hidden(y))  # [B, mlp_hidden]

        # Output projection
        if self._tied:
            # F.linear(u, weight, bias) computes u @ weight.T + bias
            logits = F.linear(u, self.output_weight, self.output_bias)
        else:
            logits = self.output(u)

        return logits
