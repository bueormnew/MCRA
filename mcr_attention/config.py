# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""MCR-Attention V4.1 configuration.

Centralized, validated configuration for the V4 multi-scale recurrent
attention model. V4 keeps every V3 field (so V3 checkpoints load) and adds
performance knobs: the chunked fp32 scan, batched memory, and the explicit
architecture ``arch_version`` used by the compatibility layer.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass


@dataclass
class MCRConfig:
    """Configuration for the MCR-Attention V3.0 model.

    Backward compatible with V2: every V2 field is preserved with the same
    default semantics. V3-only fields (``num_layers``, ``ffn_*``,
    ``arch_version`` ...) carry sensible defaults.

    Attributes:
        vocab_size: Size of the token vocabulary.
        d_model: Model (residual stream) embedding dimension. Must be even (RoPE).
        d_state: Recurrent hidden-state dimension per scale.
        num_scales: Number of independent recurrent memory scales (K).
        num_layers: Number of stacked MCR blocks (depth). V3 adds depth while
            keeping O(N) training / O(1) streaming inference.
        scale_min: Nominal shortest window length (used to initialize decay).
        scale_factor: Geometric factor between successive nominal scale lengths.
        rope_base: Base frequency for Rotary Position Encoding.
        dropout: Dropout probability applied during training.
        use_input_gate: Apply a learned sigmoid input gate in each scale.
        use_rope: Apply RoPE to the input embeddings.
        init_scales_geometric: Initialize each scale's decay geometrically from
            ``scale_lengths`` so the model is multi-scale from step 0.
        ffn_type: Feed-forward type per block: ``"swiglu"`` or ``"gelu"``.
        ffn_hidden: Feed-forward inner size. ``0`` => auto (``8/3 * d_model``).
        tie_embeddings: Tie embedding weights with the language head.
        mlp_hidden: Language head MLP hidden dim (kept for V2/V3 compatibility).
        max_seq_len: Informational only in V4 — the recurrence and RoPE are
            unbounded, so the model can process arbitrarily long sequences.
        arch_version: Architecture version tag used by the compatibility layer.
        scan_mode: ``"chunked"`` (default: fp32 hierarchical scan; uses the
            optional Triton kernel automatically on CUDA), ``"triton"``
            (force the Triton kernel), ``"analytic"`` (V3-style float64
            cumsum) or ``"sequential"`` (for-loop reference / debugging).
        scan_chunk_size: Positions per chunk in the hierarchical scan.
        memory_impl: ``"auto"`` (V4 default: batched einsum on CUDA, per-scale
            loop on CPU), ``"batched"`` (all scales in one einsum) or
            ``"looped"`` (per-scale Python loop — V3-style, for benchmarking).
    """

    vocab_size: int = 32000
    d_model: int = 512
    d_state: int = 128
    num_scales: int = 8
    num_layers: int = 6
    scale_min: int = 256
    scale_factor: int = 2
    rope_base: float = 10000.0
    dropout: float = 0.1
    use_input_gate: bool = True
    use_rope: bool = True
    init_scales_geometric: bool = True
    ffn_type: str = "swiglu"
    ffn_hidden: int = 0
    tie_embeddings: bool = False
    mlp_hidden: int = 2048
    max_seq_len: int = 32768
    arch_version: str = "4.1.0"
    # V4 performance knobs.
    scan_mode: str = "chunked"   # "chunked" (V4 default) | "analytic" (V3-style) | "sequential" (debug)
    scan_chunk_size: int = 64    # chunk size for the hierarchical scan
    memory_impl: str = "auto"    # "auto" (batched on CUDA, looped on CPU) | "batched" | "looped"

    def __post_init__(self) -> None:
        """Validate configuration parameters after initialization."""
        if not isinstance(self.vocab_size, int) or self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be a positive integer, got {self.vocab_size}")
        if not isinstance(self.d_model, int) or self.d_model <= 0:
            raise ValueError(f"d_model must be a positive integer, got {self.d_model}")
        if self.d_model % 2 != 0:
            raise ValueError(f"d_model must be even for RoPE, got {self.d_model}")
        if not isinstance(self.d_state, int) or self.d_state <= 0:
            raise ValueError(f"d_state must be a positive integer, got {self.d_state}")
        if not isinstance(self.num_scales, int) or self.num_scales < 1:
            raise ValueError(f"num_scales must be at least 1, got {self.num_scales}")
        if not isinstance(self.num_layers, int) or self.num_layers < 1:
            raise ValueError(f"num_layers must be at least 1, got {self.num_layers}")
        if not isinstance(self.scale_min, int) or self.scale_min < 1:
            raise ValueError(f"scale_min must be a positive integer, got {self.scale_min}")
        if not isinstance(self.scale_factor, int) or self.scale_factor < 2:
            raise ValueError(f"scale_factor must be an integer >= 2, got {self.scale_factor}")
        if not isinstance(self.dropout, (int, float)) or not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.ffn_type not in ("swiglu", "gelu"):
            raise ValueError(f"ffn_type must be 'swiglu' or 'gelu', got {self.ffn_type!r}")
        if not isinstance(self.mlp_hidden, int) or self.mlp_hidden < 0:
            raise ValueError(f"mlp_hidden must be a non-negative integer (0=auto), got {self.mlp_hidden}")
        if not isinstance(self.max_seq_len, int) or self.max_seq_len < 1:
            raise ValueError(f"max_seq_len must be a positive integer, got {self.max_seq_len}")
        if self.scan_mode not in ("chunked", "triton", "analytic", "sequential"):
            raise ValueError(
                f"scan_mode must be 'chunked', 'triton', 'analytic' or 'sequential', got {self.scan_mode!r}"
            )
        if not isinstance(self.scan_chunk_size, int) or self.scan_chunk_size < 1:
            raise ValueError(f"scan_chunk_size must be a positive integer, got {self.scan_chunk_size}")
        if self.memory_impl not in ("auto", "batched", "looped"):
            raise ValueError(f"memory_impl must be 'auto', 'batched' or 'looped', got {self.memory_impl!r}")
        if self.tie_embeddings and self.mlp_hidden not in (0, self.d_model):
            warnings.warn(
                "tie_embeddings=True is ignored because mlp_hidden "
                f"({self.mlp_hidden}) != d_model ({self.d_model}). "
                "Set mlp_hidden=d_model (or 0 for auto) to actually tie embeddings.",
                stacklevel=2,
            )

    @property
    def scale_lengths(self) -> list[int]:
        """Nominal window length per scale ``L_k = scale_min * scale_factor^(k-1)``.

        In V3 the scales do not window the input (this keeps training and
        streaming identical). The nominal lengths are instead used to initialize
        each scale's decay so that scale ``k`` has an effective memory horizon
        of roughly ``L_k`` tokens from step 0.
        """
        return [
            self.scale_min * (self.scale_factor ** (k - 1))
            for k in range(1, self.num_scales + 1)
        ]

    @property
    def resolved_ffn_hidden(self) -> int:
        """Effective feed-forward inner size (auto = round(8/3 * d_model))."""
        if self.ffn_hidden and self.ffn_hidden > 0:
            return self.ffn_hidden
        return max(1, round(8.0 / 3.0 * self.d_model))


# Backward-compatible alias (V2 exposed ``MCRAttentionConfig``).
MCRAttentionConfig = MCRConfig
