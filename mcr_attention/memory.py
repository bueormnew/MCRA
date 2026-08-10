# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Multi-scale recurrent memory for MCR-Attention V3.0.

K independent linear-recurrent scales, each with a learned element-wise decay
``a = exp(-softplus(lambda))`` and an input projection. The V3 memory differs
from V2 in two key ways that preserve the linear-cost philosophy:

1. **No windowing.** Every scale scans the full sequence (training) or runs the
   single-step recurrence (streaming). This makes the training math *identical*
   to the streaming math — closing the V2 train/inference gap.
2. **Geometric decay initialization.** ``lambda`` is initialized so that scale
   ``k`` has an effective memory horizon of roughly ``L_k = scale_min *
   scale_factor^(k-1)`` tokens. The model is genuinely multi-scale from step 0
   instead of relying on optimization to discover it.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mcr_attention.config import MCRConfig
from mcr_attention.scan import parallel_scan


def _geometric_lambda(window_length: int) -> float:
    """Return ``lambda`` so that ``exp(-softplus(lambda)) == exp(-1/L)``.

    Gives an effective decay horizon of roughly ``L`` tokens
    (contribution drops by ``1/e`` after ``L`` steps).
    """
    if window_length <= 0:
        window_length = 1
    target = 1.0 / window_length
    # inverse-softplus: lambda = log(e^target - 1)
    return math.log(math.expm1(target))


class RecurrentScale(nn.Module):
    """One memory scale: decay, input matrix, optional gate, output projection.

    Recurrence (parallel scan / single step): ``h_t = a * h_(t-1) + B @ e_t``.
    """

    def __init__(self, config: MCRConfig, scale_length: int, geometric_init: bool) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.d_state = config.d_state
        self.scale_length = scale_length
        self.use_input_gate = config.use_input_gate
        # Chunk size for the scan — taken from config for T4 memory safety.
        self.scan_chunk_size = getattr(config, "scan_chunk_size", 512)

        # Learnable decay: a = exp(-softplus(lambda)) in (0, 1).
        lambda_param = nn.Parameter(torch.zeros(config.d_state))
        if geometric_init:
            lam = _geometric_lambda(scale_length)
            with torch.no_grad():
                lambda_param.fill_(lam)
        self.lambda_param = lambda_param

        self.B_matrix = nn.Linear(config.d_model, config.d_state, bias=False)
        if self.use_input_gate:
            self.gate_proj = nn.Linear(config.d_model, config.d_state)
        self.out_proj = nn.Linear(config.d_state, config.d_model)

    def _log_decay(self) -> torch.Tensor:
        return -F.softplus(self.lambda_param)  # [d_state], <= 0

    def forward_causal(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Parallel scan over the full sequence; return memory at every position.

        Args:
            x: ``[B, N, d_model]``.
            mask: ``[B, N]`` optional binary mask.

        Returns:
            ``[B, N, d_model]`` compressed memory at each position.
        """
        B, N, _ = x.shape
        log_a = self._log_decay()
        projected = self.B_matrix(x)  # [B, N, d_state]
        if self.use_input_gate:
            projected = projected * torch.sigmoid(self.gate_proj(x))
        # Expand log decay without extra allocation where possible: parallel_scan
        # handles chunked memory, so expanding to [B,N,D] is chunked internally.
        # Use expand which is a view (no copy) before .double() inside scan.
        log_decays = log_a.view(1, 1, -1).expand(B, N, -1)
        hiddens = parallel_scan(log_decays, projected, mask, chunk_size=self.scan_chunk_size)  # [B, N, d_state]
        return self.out_proj(hiddens)  # [B, N, d_model]

    def step(self, e_t: torch.Tensor, h_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step recurrence for streaming inference.

        Args:
            e_t: ``[B, d_model]`` current representation.
            h_prev: ``[B, d_state]`` previous hidden state.

        Returns:
            (``c_k [B, d_model]`` memory output, ``h_new [B, d_state]``).
        """
        a = torch.exp(-F.softplus(self.lambda_param))  # [d_state]
        projected = self.B_matrix(e_t)
        if self.use_input_gate:
            projected = projected * torch.sigmoid(self.gate_proj(e_t))
        h_new = a * h_prev + projected
        return self.out_proj(h_new), h_new


class MultiScaleMemory(nn.Module):
    """K independent recurrent scales stacked along a new ``K`` axis.

    Input ``x [B, N, d_model]`` -> ``C_all [B, N, K, d_model]``.
    """

    def __init__(self, config: MCRConfig) -> None:
        super().__init__()
        self.config = config
        self.num_scales = config.num_scales
        self.d_state = config.d_state
        self.scales = nn.ModuleList(
            RecurrentScale(config, L, config.init_scales_geometric)
            for L in config.scale_lengths
        )

    def forward_causal(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return memory vectors at ALL positions for every scale.

        Returns:
            ``[B, N, K, d_model]`` — memory-efficient allocation (no list+stack
            duplication): allocates final tensor once and fills per scale.
        """
        B, N, _ = x.shape
        # Allocate output once — avoids list([B,N,d] *K) + stack duplicate (~2x)
        # Use dtype/device from x (correct under autocast fp16).
        out = torch.empty(B, N, self.num_scales, self.config.d_model, device=x.device, dtype=x.dtype)
        for idx, scale in enumerate(self.scales):
            # Each scale's output is [B,N,d_model]; copy into slice then free temp.
            out[:, :, idx, :] = scale.forward_causal(x, mask)
        return out  # [B, N, K, d_model]

    def step(
        self, e_t: torch.Tensor, states: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Streaming: update all K states; return ``C [B, K, d_model]`` and new states."""
        memories: list[torch.Tensor] = []
        new_states: list[torch.Tensor] = []
        for scale, h_prev in zip(self.scales, states):
            c_k, h_new = scale.step(e_t, h_prev)
            memories.append(c_k)
            new_states.append(h_new)
        return torch.stack(memories, dim=1), new_states  # [B, K, d_model], list

    def init_states(self, batch_size: int) -> list[torch.Tensor]:
        """K zero-state tensors ``[B, d_state]`` on the module's device."""
        device = next(self.parameters()).device
        return [torch.zeros(batch_size, self.d_state, device=device) for _ in range(self.num_scales)]
