# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Legacy V2.0 architecture (compatibility layer).

This module reproduces the **original MCR-Attention V2.0** architecture
verbatim (windowed offline forward, single next-token training target, the V2
router with internal residual + norm). It exists so that models saved with the
V2 codebase keep loading and running with **bit-exact** behavior.

The public :func:`mcr_attention.api.load_model` auto-detects the architecture
version from the saved ``config.json`` and instantiates the right class:

* no ``arch_version`` / no ``num_layers``  -> V2 legacy (this module)
* ``arch_version`` starts with ``"3"``      -> V3 (:class:`mcr_attention.model.MCRModel`)

To migrate an old model to V3, use :func:`mcr_attention.compat.convert_v2_to_v3`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mcr_attention.config import MCRConfig
from mcr_attention.embedding import EmbeddingLayer
from mcr_attention.head import LanguageHead
from mcr_attention.norm import RMSNorm
from mcr_attention.scan import associative_scan


class _V2RecurrentScale(nn.Module):
    """V2 single scale: windowed parallel scan, learned decay, input gate."""

    def __init__(self, config: MCRConfig, scale_length: int) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.d_state = config.d_state
        self.scale_length = scale_length
        self.use_input_gate = config.use_input_gate
        self.lambda_param = nn.Parameter(torch.zeros(config.d_state))
        self.B_matrix = nn.Linear(config.d_model, config.d_state, bias=False)
        if self.use_input_gate:
            self.gate_proj = nn.Linear(config.d_model, config.d_state)
        self.out_proj = nn.Linear(config.d_state, config.d_model)

    def _scan(self, x: torch.Tensor, mask: torch.Tensor | None, all_positions: bool) -> torch.Tensor:
        B, L, _ = x.shape
        log_a = -F.softplus(self.lambda_param)
        projected = self.B_matrix(x)
        if self.use_input_gate:
            projected = projected * torch.sigmoid(self.gate_proj(x))
        log_decays = log_a.view(1, 1, -1).expand(B, L, -1)
        hiddens = associative_scan(log_decays, projected, mask)
        return self.out_proj(hiddens)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._scan(x, mask, all_positions=False)[:, -1, :]

    def step(self, e_t: torch.Tensor, h_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = torch.exp(-F.softplus(self.lambda_param))
        projected = self.B_matrix(e_t)
        if self.use_input_gate:
            projected = projected * torch.sigmoid(self.gate_proj(e_t))
        h_new = a * h_prev + projected
        return self.out_proj(h_new), h_new


class _V2MultiScaleMemory(nn.Module):
    """V2 multi-scale memory with geometric window lengths."""

    def __init__(self, config: MCRConfig) -> None:
        super().__init__()
        self.config = config
        self.num_scales = config.num_scales
        self.d_state = config.d_state
        self.scales = nn.ModuleList(
            _V2RecurrentScale(config, L) for L in config.scale_lengths
        )

    def forward(self, embeddings: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        N = embeddings.shape[1]
        memories = []
        for scale in self.scales:
            L_k = scale.scale_length
            if N >= L_k:
                window = embeddings[:, -L_k:, :]
                mw = mask[:, -L_k:] if mask is not None else None
            else:
                window = embeddings
                mw = mask
            memories.append(scale(window, mw))
        return torch.stack(memories, dim=1)

    def step(self, e_t: torch.Tensor, states: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        memories, new_states = [], []
        for scale, h_prev in zip(self.scales, states):
            c_k, h_new = scale.step(e_t, h_prev)
            memories.append(c_k)
            new_states.append(h_new)
        return torch.stack(memories, dim=1), new_states

    def init_states(self, batch_size: int) -> list[torch.Tensor]:
        device = next(self.parameters()).device
        return [torch.zeros(batch_size, self.d_state, device=device) for _ in range(self.num_scales)]


class _V2AttentionRouter(nn.Module):
    """V2 router: 1xK attention with internal residual + RMSNorm."""

    def __init__(self, config: MCRConfig) -> None:
        super().__init__()
        d = config.d_model
        self.W_q = nn.Linear(2 * d, d, bias=True)
        self.W_k = nn.Linear(d, d, bias=False)
        self.W_v = nn.Linear(d, d, bias=False)
        self.W_o = nn.Linear(d, d, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self.norm = RMSNorm(d)
        self.d_k = d

    def forward(self, C: torch.Tensor, e_N: torch.Tensor) -> torch.Tensor:
        c_K = C[:, -1, :]
        q = self.W_q(torch.cat([c_K, e_N], dim=-1)).unsqueeze(1)
        K_a = self.W_k(C)
        V_a = self.W_v(C)
        scores = torch.matmul(q, K_a.transpose(-2, -1)) / math.sqrt(self.d_k)
        alpha = F.softmax(scores, dim=-1)
        context = torch.matmul(alpha, V_a).squeeze(1)
        z = self.dropout(self.W_o(context))
        return self.norm(e_N + z)


class MCRAttentionModelV2(nn.Module):
    """Original V2.0 model: Embedding -> windowed Memory -> Router -> Head."""

    ARCH_VERSION = "2.0"

    def __init__(self, config: MCRConfig) -> None:
        super().__init__()
        # Mark this checkpoint as V2 so load_model routes to the legacy class.
        config.arch_version = "2.0"
        self.config = config
        self.embedding = EmbeddingLayer(config)
        self.memory = _V2MultiScaleMemory(config)
        self.router = _V2AttentionRouter(config)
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

    def forward(self, token_ids: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        embeddings = self.embedding(token_ids, offset=0)
        C = self.memory(embeddings, mask)
        e_N = embeddings[:, -1, :]
        y = self.router(C, e_N)
        return self.head(y)

    def stream_step(
        self, token_id: torch.Tensor, states: list[torch.Tensor], position: int
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        e_t = self.embedding(token_id, offset=position).squeeze(1)
        C, new_states = self.memory.step(e_t, states)
        y = self.router(C, e_t)
        return self.head(y), new_states

    def init_stream_states(self, batch_size: int) -> list[torch.Tensor]:
        return self.memory.init_states(batch_size)
