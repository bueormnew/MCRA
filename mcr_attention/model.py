# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""MCR-Attention V3.0 language model.

Wires components as::

    Token IDs -> [Embedding + RoPE] -> [MCRBlock x num_layers] -> Norm -> LanguageHead -> logits

The model exposes a **causal, multi-position** parallel forward (training) and
a **single-token streaming** step (inference) that compute *exactly the same
mathematics* at each position. This closes the V2 train/inference gap: what the
model learns is what it does at generation time.

Complexity (mission preserved):
    Training  (parallel scan + router + FFN per block): O(N) time, O(N) memory
    Streaming (single recurrence step per block):       O(1) per token, O(layers*K*d_state) state

Gradient checkpointing (``config.gradient_checkpointing=True``) trades ~20%
extra compute for ~40% memory saving by recomputing block activations on
backward — essential for B=2, L=2048, 50M params on a 14 GiB T4.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint as _ckpt

from mcr_attention.block import MCRBlock
from mcr_attention.config import MCRConfig
from mcr_attention.embedding import EmbeddingLayer
from mcr_attention.head import LanguageHead
from mcr_attention.norm import RMSNorm

# States for streaming are organized as: list over layers, each a list over
# scales of [B, d_state] tensors.
BlockStates = list[torch.Tensor]
ModelStates = list[BlockStates]


class MCRModel(nn.Module):
    """Complete MCR-Attention V3.0 autoregressive language model."""

    def __init__(self, config: MCRConfig) -> None:
        super().__init__()
        self.config = config

        self.embedding = EmbeddingLayer(config)
        self.blocks = nn.ModuleList([MCRBlock(config) for _ in range(config.num_layers)])
        self.norm_f = RMSNorm(config.d_model)

        if config.tie_embeddings:
            self.head = LanguageHead(config, embed_weight=self.embedding.token_embedding.weight)
        else:
            self.head = LanguageHead(config)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ------------------------------------------------------------------ forward

    def forward(
        self, token_ids: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Causal, multi-position forward for language-model training.

        Args:
            token_ids: ``[B, N]`` integer token IDs.
            mask: ``[B, N]`` optional binary mask (1=valid, 0=padding).

        Returns:
            Logits ``[B, N, vocab_size]`` — prediction at position ``t`` is for
            token ``t+1``.
        """
        x = self.embedding(token_ids, offset=0)  # [B, N, d]
        use_ckpt = getattr(self.config, "gradient_checkpointing", False) or getattr(self.config, "use_gradient_checkpointing", False)
        for block in self.blocks:
            if use_ckpt and self.training:
                # Checkpoint per block to cut activation memory ~40% at ~20% time cost.
                # use_reentrant=False is safe and more memory-efficient.
                x = _ckpt.checkpoint(block.forward_causal, x, mask, use_reentrant=False)
            else:
                x = block.forward_causal(x, mask)
        x = self.norm_f(x)
        return self.head(x)  # [B, N, vocab]

    def forward_causal(self, token_ids: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Alias of :meth:`forward` (multi-position causal LM)."""
        return self.forward(token_ids, mask)

    def predict_next(self, token_ids: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Convenience: next-token logits ``[B, vocab]`` after the last position."""
        return self.forward(token_ids, mask)[:, -1, :]

    # ----------------------------------------------------------------- streaming

    def stream_step(
        self, token_id: torch.Tensor, states: ModelStates, position: int
    ) -> tuple[torch.Tensor, ModelStates]:
        """Single-token streaming update.

        Args:
            token_id: ``[B, 1]`` token IDs.
            states: per-layer list of per-scale hidden states.
            position: current position index (RoPE offset).

        Returns:
            (logits ``[B, vocab]``, new ``states``).
        """
        x = self.embedding(token_id, offset=position)  # [B, 1, d]
        x = x.squeeze(1)  # [B, d]
        new_states: ModelStates = []
        for block, block_states in zip(self.blocks, states):
            x, ns = block.step(x, block_states)
            new_states.append(ns)
        y = self.norm_f(x)
        logits = self.head(y)  # [B, vocab]
        return logits, new_states

    def init_stream_states(self, batch_size: int) -> ModelStates:
        """Per-layer memory states for streaming (list over layers of per-scale states)."""
        return [block.init_states(batch_size) for block in self.blocks]


# Backward-compatible aliases (V2 names).
MCRAttentionModel = MCRModel
