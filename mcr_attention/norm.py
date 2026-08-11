# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Normalization layers for MCR-Attention."""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    ``output = x / RMS(x) * weight`` with ``RMS(x) = sqrt(mean(x^2) + eps)``.
    Computed in float32 internally for fp16/bf16 stability (no re-centering,
    no bias — cheaper than LayerNorm at comparable quality).

    V4: when the input is already float32 (the common training case) the
    normalization runs directly in-place-friendly fp32 ops — no wasteful
    float() copies; only fp16/bf16 inputs pay the cast cost.

    Args:
        d_model: Feature dimension.
        eps: Small constant for numerical stability.
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.float32:
            rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (x / rms) * self.weight
        orig_dtype = x.dtype
        x = x.float()
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x / rms) * self.weight.float()
        return out.to(orig_dtype)
