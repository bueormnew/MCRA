# SPDX-License-Identifier: BUEORM-MCR-CRL-1.0
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# BUEORM MCR-Attention Community & Research License v1.0 - Non-commercial use only.
# Contact: dalusx64@gmail.com | GitHub: bueormnew
"""Normalization layers for MCR-Attention."""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Computes output = x / RMS(x) * weight, where RMS(x) = sqrt(mean(x^2) + eps).
    Unlike LayerNorm, RMSNorm does not re-center activations (no bias term),
    which reduces computation while maintaining comparable performance.

    Args:
        d_model: Dimension of the input features.
        eps: Small constant for numerical stability. Default: 1e-8.
    """

    def __init__(self, d_model: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMS normalization.

        Args:
            x: Input tensor of shape (..., d_model).

        Returns:
            Normalized tensor of the same shape as input.
        """
        # Compute RMS: sqrt(mean(x^2) + eps)
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # Normalize and scale
        return (x / rms) * self.weight
