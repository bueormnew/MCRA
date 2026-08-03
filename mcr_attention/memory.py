# SPDX-License-Identifier: BUEORM-MCR-CRL-1.0
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# BUEORM MCR-Attention Community & Research License v1.0 - Non-commercial use only.
# Contact: dalusx64@gmail.com | GitHub: bueormnew
"""Recurrent memory scale and multi-scale memory modules for MCR-Attention."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mcr_attention.config import MCRAttentionConfig
from mcr_attention.scan import associative_scan


class RecurrentScale(nn.Module):
    """One memory scale with decay a^(k), input matrix B^(k), output projection.

    Implements a linear recurrence with learned element-wise decay:
        h_t = a ⊙ h_(t-1) + B^(k) @ e_t

    Supports both parallel mode (via associative scan) and streaming mode
    (single-step recurrence).

    Input:  x [B, L_k, d_model] — windowed embeddings
            mask [B, L_k] (optional) — padding mask (1=valid, 0=padding)
    Output: c_k [B, d_model] — compressed memory vector
    """

    def __init__(self, config: MCRAttentionConfig, scale_length: int) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.d_state = config.d_state
        self.scale_length = scale_length
        self.use_input_gate = config.use_input_gate

        # Learnable decay parameter: a = exp(-softplus(lambda_param)) ∈ (0, 1)
        self.lambda_param = nn.Parameter(torch.zeros(config.d_state))

        # Input projection: B^(k) ∈ R^(d_state × d_model)
        self.B_matrix = nn.Linear(config.d_model, config.d_state, bias=False)

        # Optional input gate
        if self.use_input_gate:
            self.gate_proj = nn.Linear(config.d_model, config.d_state)

        # Output projection: c_k = W_o @ h_final + b_o
        self.out_proj = nn.Linear(config.d_state, config.d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Parallel mode forward pass using associative scan.

        Args:
            x: [B, L_k, d_model] — windowed embeddings
            mask: [B, L_k] optional binary mask (1=valid, 0=padding)

        Returns:
            c_k: [B, d_model] — compressed memory vector
        """
        B, L, _ = x.shape

        # Compute log-decay (always negative, so a = exp(log_a) ∈ (0, 1))
        log_a = -F.softplus(self.lambda_param)  # [d_state]

        # Input projection: B^(k) @ e_t for all positions
        projected = self.B_matrix(x)  # [B, L, d_state]

        # Optional input gate: g_t = sigmoid(W_g @ e_t + b_g)
        if self.use_input_gate:
            gate = torch.sigmoid(self.gate_proj(x))  # [B, L, d_state]
            projected = projected * gate

        # Broadcast log_a to [B, L, d_state]
        log_decays = log_a.unsqueeze(0).unsqueeze(0).expand(B, L, -1)

        # Parallel scan to compute all hidden states
        hiddens = associative_scan(log_decays, projected, mask)  # [B, L, d_state]

        # Take the final hidden state
        h_final = hiddens[:, -1, :]  # [B, d_state]

        # Output projection
        c_k = self.out_proj(h_final)  # [B, d_model]

        return c_k

    def forward_causal(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Causal forward: return projected memory at ALL positions.

        Same as forward() but returns the output projection at every position,
        not just the last one. This enables multi-position causal LM training.

        Args:
            x: [B, L_k, d_model] — windowed embeddings
            mask: [B, L_k] optional binary mask (1=valid, 0=padding)

        Returns:
            c_k_all: [B, L_k, d_model] — compressed memory at each position
        """
        B, L, _ = x.shape

        log_a = -F.softplus(self.lambda_param)  # [d_state]
        projected = self.B_matrix(x)  # [B, L, d_state]

        if self.use_input_gate:
            gate = torch.sigmoid(self.gate_proj(x))  # [B, L, d_state]
            projected = projected * gate

        log_decays = log_a.unsqueeze(0).unsqueeze(0).expand(B, L, -1)
        hiddens = associative_scan(log_decays, projected, mask)  # [B, L, d_state]

        # Project ALL positions (not just last)
        c_k_all = self.out_proj(hiddens)  # [B, L, d_model]

        return c_k_all

    def step(
        self, e_t: torch.Tensor, h_prev: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step recurrence for streaming inference.

        Args:
            e_t: [B, d_model] — current token embedding
            h_prev: [B, d_state] — previous hidden state

        Returns:
            c_k: [B, d_model] — memory output
            h_new: [B, d_state] — updated hidden state
        """
        # Compute decay: a = exp(-softplus(lambda_param)) ∈ (0, 1)
        a = torch.exp(-F.softplus(self.lambda_param))  # [d_state]

        # Input projection
        projected = self.B_matrix(e_t)  # [B, d_state]

        # Optional input gate
        if self.use_input_gate:
            gate = torch.sigmoid(self.gate_proj(e_t))  # [B, d_state]
            projected = projected * gate

        # Recurrence: h_new = a ⊙ h_prev + projected
        h_new = a * h_prev + projected  # [B, d_state]

        # Output projection
        c_k = self.out_proj(h_new)  # [B, d_model]

        return c_k, h_new


class MultiScaleMemory(nn.Module):
    """Manages K independent recurrent scales with geometric window lengths.

    Each scale k operates on a window of the last L_k tokens from the input
    embeddings, where L_k = scale_min * scale_factor^(k-1). The scales are
    completely independent — modifying one scale's input does not affect
    another scale's output. No warm carry-over between scales.

    Input:  embeddings [B, N, d_model]
    Output: C [B, K, d_model] — stacked memory vectors
    """

    def __init__(self, config: MCRAttentionConfig) -> None:
        super().__init__()
        self.config = config
        self.num_scales = config.num_scales
        self.d_state = config.d_state

        # Create K independent RecurrentScale modules with geometric window lengths
        self.scales = nn.ModuleList(
            [
                RecurrentScale(config, scale_length)
                for scale_length in config.scale_lengths
            ]
        )

    def forward(
        self, embeddings: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Parallel mode: extract window per scale, run each, stack into C.

        Args:
            embeddings: [B, N, d_model] — full sequence embeddings
            mask: [B, N] optional binary mask (1=valid, 0=padding)

        Returns:
            C: [B, K, d_model] — stacked memory matrix
        """
        N = embeddings.shape[1]
        memories: list[torch.Tensor] = []

        for scale in self.scales:
            L_k = scale.scale_length

            # Extract window: last L_k tokens, or all if N < L_k
            if N >= L_k:
                window = embeddings[:, -L_k:, :]
                mask_window = mask[:, -L_k:] if mask is not None else None
            else:
                window = embeddings
                mask_window = mask

            c_k = scale(window, mask_window)
            memories.append(c_k)

        # Stack: [B, K, d_model]
        C = torch.stack(memories, dim=1)
        return C

    def forward_causal(
        self, embeddings: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Causal mode: return memory vectors at ALL positions for each scale.

        For each position t and each scale k, computes the compressed memory
        c_k(t) representing the history up to position t. This enables
        multi-position causal language modeling where every position produces
        a prediction.

        The key insight: for causal LM, all scales see the SAME full sequence
        (no windowing), because we need predictions at every position. The
        recurrence naturally handles "forgetting" via the learned decay — shorter
        scales forget faster, longer scales retain more.

        Args:
            embeddings: [B, N, d_model] — full sequence embeddings
            mask: [B, N] optional binary mask (1=valid, 0=padding)

        Returns:
            C_all: [B, N, K, d_model] — memory matrix at every position
        """
        B, N, _ = embeddings.shape
        all_scale_outputs: list[torch.Tensor] = []

        for scale in self.scales:
            # Each scale processes the full sequence causally
            # forward_causal returns [B, N, d_model]
            c_k_all = scale.forward_causal(embeddings, mask)
            all_scale_outputs.append(c_k_all)

        # Stack scales: [B, N, K, d_model]
        C_all = torch.stack(all_scale_outputs, dim=2)
        return C_all

    def step(
        self, e_t: torch.Tensor, states: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Streaming: update all K states with current token, return C and new states.

        Args:
            e_t: [B, d_model] — current token embedding
            states: list of K tensors, each [B, d_state] — previous hidden states

        Returns:
            C: [B, K, d_model] — stacked memory vectors
            new_states: list of K tensors, each [B, d_state] — updated hidden states
        """
        memories: list[torch.Tensor] = []
        new_states: list[torch.Tensor] = []

        for scale, h_prev in zip(self.scales, states):
            c_k, h_new = scale.step(e_t, h_prev)
            memories.append(c_k)
            new_states.append(h_new)

        # Stack: [B, K, d_model]
        C = torch.stack(memories, dim=1)
        return C, new_states

    def init_states(self, batch_size: int) -> list[torch.Tensor]:
        """Initialize K zero-state tensors.

        Args:
            batch_size: number of sequences in batch

        Returns:
            List of K zero tensors, each [B, d_state], on the same device
            as module parameters.
        """
        # Get device from module parameters
        device = next(self.parameters()).device
        return [
            torch.zeros(batch_size, self.d_state, device=device)
            for _ in range(self.num_scales)
        ]
