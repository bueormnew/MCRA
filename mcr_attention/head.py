# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Language head for MCR-Attention V4.0.

Two-layer GELU MLP projecting the residual stream to vocabulary logits, with
optional embedding weight tying. ``mlp_hidden == 0`` resolves to
``4 * d_model`` automatically.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mcr_attention.config import MCRConfig


class LanguageHead(nn.Module):
    """Final MLP projection from context vector to raw vocabulary logits.

    Input:  ``y [..., d_model]``.
    Output: ``logits [..., vocab_size]`` (raw, no softmax).
    """

    def __init__(self, config: MCRConfig, embed_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.config = config
        self.tie_embeddings = config.tie_embeddings

        mlp_hidden = config.mlp_hidden if config.mlp_hidden > 0 else 4 * config.d_model
        self.mlp_hidden = mlp_hidden
        self.hidden = nn.Linear(config.d_model, mlp_hidden)

        can_tie = (
            self.tie_embeddings
            and embed_weight is not None
            and mlp_hidden == config.d_model
        )
        if can_tie:
            self.output_weight = embed_weight  # shared, not a copy
            self.output_bias = nn.Parameter(torch.zeros(config.vocab_size))
            self._tied = True
        else:
            self.output = nn.Linear(mlp_hidden, config.vocab_size)
            self._tied = False

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        u = F.gelu(self.hidden(y))  # [..., mlp_hidden]
        if self._tied:
            return F.linear(u, self.output_weight, self.output_bias)
        return self.output(u)
