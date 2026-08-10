# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""MCR-Attention V3.0 configuration.

Centralized, validated configuration for the V3 multi-scale recurrent
attention model. Adds **stacked blocks** (depth), an explicit architecture
``arch_version`` for the compatibility layer, geometric decay initialization,
and a per-block feed-forward network — all while keeping every existing V2
field so that legacy checkpoints still load.
"""

from __future__ import annotations

from dataclasses import dataclass, field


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
        mlp_hidden: Language head MLP hidden dim (kept for V2 compatibility).
        max_seq_len: Maximum supported sequence length.
        arch_version: Architecture version tag used by the compatibility layer.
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
    arch_version: str = "3.0.0"
    # --- V3.1 efficiency additions (backward compatible, default off/512) ---
    gradient_checkpointing: bool = False  # trade compute for memory per block
    scan_chunk_size: int = 512  # 0/None = no chunking; 512 is T4-safe for L=2048
    use_gradient_checkpointing: bool = False  # alias for HF compat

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
        # Normalize efficiency aliases
        if getattr(self, "use_gradient_checkpointing", False):
            self.gradient_checkpointing = True
        if self.scan_chunk_size is not None and self.scan_chunk_size < 0:
            raise ValueError(f"scan_chunk_size must be >=0 or None, got {self.scan_chunk_size}")
        if self.scan_chunk_size == 0:
            self.scan_chunk_size = None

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
