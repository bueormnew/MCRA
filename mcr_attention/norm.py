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
    Computed in float32 internally for fp16/bf16 stability. No re-centering
    (no bias), which is cheaper than LayerNorm at comparable quality.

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
        orig_dtype = x.dtype
        x = x.float()
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x / rms) * self.weight.float()
        return out.to(orig_dtype)
