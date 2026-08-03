# SPDX-License-Identifier: BUEORM-MCR-CRL-1.0
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# BUEORM MCR-Attention Community & Research License v1.0 - Non-commercial use only.
# Contact: dalusx64@gmail.com | GitHub: bueormnew
"""Complete MCR-Attention V2.0 language model."""

from __future__ import annotations

import torch
import torch.nn as nn

from mcr_attention.config import MCRAttentionConfig
from mcr_attention.embedding import EmbeddingLayer
from mcr_attention.head import LanguageHead
from mcr_attention.memory import MultiScaleMemory
from mcr_attention.router import AttentionRouter


class MCRAttentionModel(nn.Module):
    """Complete MCR-Attention V2.0 language model.

    Wires components as: EmbeddingLayer → MultiScaleMemory → AttentionRouter → LanguageHead

    Offline mode:
        Input:  token_ids [B, N]
        Output: logits [B, vocab_size] (prediction for next token)

    Streaming mode:
        Input:  token_id [B, 1], states
        Output: logits [B, vocab_size], new_states
    """

    def __init__(self, config: MCRAttentionConfig) -> None:
        super().__init__()
        self.config = config

        # Component pipeline: Embedding → MultiScaleMemory → AttentionRouter → LanguageHead
        self.embedding = EmbeddingLayer(config)
        self.memory = MultiScaleMemory(config)
        self.router = AttentionRouter(config)

        # Language head with optional embedding weight tying
        if config.tie_embeddings:
            self.head = LanguageHead(
                config, embed_weight=self.embedding.token_embedding.weight
            )
        else:
            self.head = LanguageHead(config)

        # Apply weight initialization
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """Initialize weights for the model.

        - Linear layers (weight.ndim >= 2): Xavier uniform
        - Linear biases: zeros
        - Embedding weights: normal(0, 0.02) — already handled by EmbeddingLayer
        - lambda_param in RecurrentScale: left at zeros (default)
        """
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            # EmbeddingLayer already initializes with normal(0, 0.02),
            # but re-applying here ensures consistency for any added embeddings.
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, token_ids: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Offline parallel forward pass.

        Args:
            token_ids: Integer token IDs of shape [B, N].
            mask: Optional binary mask of shape [B, N] (1=valid, 0=padding).

        Returns:
            Logits of shape [B, vocab_size]. Raw logits, no softmax applied.
        """
        # Embedding with RoPE
        embeddings = self.embedding(token_ids, offset=0)  # [B, N, d_model]

        # Multi-scale memory compression
        C = self.memory(embeddings, mask)  # [B, K, d_model]

        # Last token embedding as router query
        e_N = embeddings[:, -1, :]  # [B, d_model]

        # Attention router combines memories
        y = self.router(C, e_N)  # [B, d_model]

        # Language head produces logits
        logits = self.head(y)  # [B, vocab_size]

        return logits

    def forward_causal(
        self, token_ids: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Causal multi-position forward pass for language modeling.

        Produces logits at EVERY position in the sequence, enabling standard
        causal LM training where loss is computed across all positions.

        At each position t, the model:
        1. Has memory states summarizing history up to t (via scan)
        2. Uses the embedding at t as the query
        3. Routes over the K memory vectors at position t
        4. Produces logits for predicting token at t+1

        This preserves the core MCR-Attention philosophy: each position's
        prediction is based on compressed multi-scale memories of its past,
        not on direct attention over all previous tokens.

        Args:
            token_ids: Integer token IDs of shape [B, N].
            mask: Optional binary mask of shape [B, N] (1=valid, 0=padding).

        Returns:
            Logits of shape [B, N, vocab_size]. Prediction at position t is
            for the token at position t+1.
        """
        B, N = token_ids.shape

        # Embedding with RoPE
        embeddings = self.embedding(token_ids, offset=0)  # [B, N, d_model]

        # Multi-scale memory at ALL positions: [B, N, K, d_model]
        C_all = self.memory.forward_causal(embeddings, mask)

        # For each position t, route over its K memories using e_t as query
        # C_all[:, t, :, :] is [B, K, d_model] — memories at position t
        # embeddings[:, t, :] is [B, d_model] — embedding at position t

        # Reshape for batch processing through the router:
        # Treat each position as a separate batch item
        C_flat = C_all.reshape(B * N, self.config.num_scales, self.config.d_model)
        e_flat = embeddings.reshape(B * N, self.config.d_model)

        # Router: [B*N, d_model]
        y_flat = self.router(C_flat, e_flat)

        # Language head: [B*N, vocab_size]
        logits_flat = self.head(y_flat)

        # Reshape back: [B, N, vocab_size]
        logits = logits_flat.reshape(B, N, self.config.vocab_size)

        return logits

    def stream_step(
        self,
        token_id: torch.Tensor,
        states: list[torch.Tensor],
        position: int,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Single-token streaming update.

        Args:
            token_id: Token ID of shape [B, 1].
            states: List of K hidden state tensors, each [B, d_state].
            position: Current position index for RoPE offset.

        Returns:
            Tuple of (logits [B, vocab_size], new_states list of K tensors).
        """
        # Embed single token with position offset
        e_t = self.embedding(token_id, offset=position)  # [B, 1, d_model]
        e_t = e_t.squeeze(1)  # [B, d_model]

        # Update all memory scales
        C, new_states = self.memory.step(e_t, states)  # [B, K, d_model], list

        # Route over memories using current token as query
        y = self.router(C, e_t)  # [B, d_model]

        # Produce logits
        logits = self.head(y)  # [B, vocab_size]

        return logits, new_states

    def init_stream_states(self, batch_size: int) -> list[torch.Tensor]:
        """Initialize streaming hidden states for all scales.

        Args:
            batch_size: Number of sequences in the batch.

        Returns:
            List of K zero tensors, each [B, d_state].
        """
        return self.memory.init_states(batch_size)
