# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""MCR-Attention V4.0 language model.

Wires components as::

    Token IDs -> [Embedding + RoPE] -> [MCRBlock x num_layers] -> Norm -> LanguageHead -> logits

The model exposes three forward modes that compute the *same recurrence*:

* **Parallel** (:meth:`MCRModel.forward`) — the causal, multi-position
  training forward (logits at every position, O(N)).
* **Chunked** (:meth:`MCRModel.forward_chunked`) — the same forward split
  into chunks that carry recurrent state, so **context length is unbounded**
  with bounded peak memory (O(chunk_size) per chunk). Mathematically identical
  to :meth:`forward` (only float summation order differs).
* **Streaming** (:meth:`MCRModel.stream_step`) — one token at a time,
  O(1) per token with O(layers · K · d_state) constant state. This is what
  generation uses, and it computes exactly the same math as the parallel
  forward at each position (no train/inference gap).

Complexity (mission preserved):
    Training  (parallel scan + router + FFN per block): O(N) time, O(N) memory
    Streaming (single recurrence step per block):       O(1) per token, O(layers*K*d_state) state
"""

from __future__ import annotations

import torch
import torch.nn as nn

from mcr_attention.block import MCRBlock
from mcr_attention.config import MCRConfig
from mcr_attention.embedding import EmbeddingLayer
from mcr_attention.head import LanguageHead
from mcr_attention.norm import RMSNorm

# Streaming states: one [K, B, d_state] tensor per layer.
ModelStates = list[torch.Tensor]


class MCRModel(nn.Module):
    """Complete MCR-Attention V4.0 autoregressive language model."""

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
        self,
        token_ids: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_states: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ModelStates]:
        """Causal, multi-position forward for language-model training.

        Args:
            token_ids: ``[B, N]`` integer token IDs.
            mask: ``[B, N]`` optional binary mask (1=valid, 0=padding).
            return_states: also return the final recurrent states
                ``[K, B, d_state]`` per layer (used by the HF prefill path).

        Returns:
            Logits ``[B, N, vocab_size]`` (prediction at position ``t`` is for
            token ``t+1``); if ``return_states``, a ``(logits, states)`` tuple.
        """
        x = self.embedding(token_ids, offset=0)  # [B, N, d]
        states: ModelStates = []
        for block in self.blocks:
            if return_states:
                x, ns = block.forward_causal_carry(x, block.init_states(token_ids.shape[0]), mask)
                states.append(ns)
            else:
                x = block.forward_causal(x, mask)
        x = self.norm_f(x)
        logits = self.head(x)  # [B, N, vocab]
        if return_states:
            return logits, states
        return logits

    def forward_causal(self, token_ids: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Alias of :meth:`forward` (multi-position causal LM)."""
        return self.forward(token_ids, mask)

    def predict_next(self, token_ids: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Convenience: next-token logits ``[B, vocab]`` after the last position."""
        return self.forward(token_ids, mask)[:, -1, :]

    def forward_chunked(
        self,
        token_ids: torch.Tensor,
        chunk_size: int = 2048,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Long-context forward with bounded memory — **unbounded length**.

        Processes ``token_ids`` in chunks of ``chunk_size``, carrying the
        recurrent memory states from chunk to chunk. The result is the same as
        :meth:`forward` on the whole sequence (only float summation order
        inside the scan differs). Peak memory is bounded by one chunk, so a
        model trained on 2k-token chunks can consume (and train on) sequences
        of any length: 100k, 1M tokens — the recurrence never resets.

        Args:
            token_ids: ``[B, N]`` token IDs (N may exceed any window size).
            chunk_size: tokens per chunk.
            mask: ``[B, N]`` optional binary mask.

        Returns:
            ``[B, N, vocab]`` logits.
        """
        B, N = token_ids.shape
        states = self.init_stream_states(B)
        out_chunks: list[torch.Tensor] = []
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            x = self.embedding(token_ids[:, start:end], offset=start)
            cm = mask[:, start:end] if mask is not None else None
            new_states: ModelStates = []
            for block, st in zip(self.blocks, states):
                x, ns = block.forward_causal_carry(x, st, cm)
                new_states.append(ns)
            states = new_states
            y = self.norm_f(x)
            out_chunks.append(self.head(y))
        return torch.cat(out_chunks, dim=1)

    # ----------------------------------------------------------------- streaming

    def stream_step(
        self, token_id: torch.Tensor, states: ModelStates, position: int
    ) -> tuple[torch.Tensor, ModelStates]:
        """Single-token streaming update (O(1) per token).

        Args:
            token_id: ``[B, 1]`` token IDs.
            states: per-layer ``[K, B, d_state]`` hidden states.
            position: current position index (RoPE offset; unbounded).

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
        """Per-layer memory states for streaming (list of ``[K, B, d_state]``)."""
        return [block.init_states(batch_size) for block in self.blocks]


# Backward-compatible aliases (V2/V3 names).
MCRAttentionModel = MCRModel
