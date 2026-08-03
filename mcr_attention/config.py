# SPDX-License-Identifier: BUEORM-MCR-CRL-1.0
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# BUEORM MCR-Attention Community & Research License v1.0 - Non-commercial use only.
# Contact: dalusx64@gmail.com | GitHub: bueormnew
"""MCR-Attention V2.0 configuration module."""

from dataclasses import dataclass


@dataclass
class MCRAttentionConfig:
    """Centralized configuration for all MCR-Attention model hyperparameters.

    Attributes:
        vocab_size: Size of the token vocabulary.
        d_model: Model embedding dimension.
        d_state: Recurrent hidden state dimension per scale.
        num_scales: Number of independent recurrent memory scales (K).
        scale_min: Minimum (shortest) window length (L_min).
        scale_factor: Geometric factor between successive scale lengths.
        rope_base: Base frequency for Rotary Position Encoding.
        dropout: Dropout probability applied during training.
        use_input_gate: Whether to apply a learned input gate in each scale.
        tie_embeddings: Whether to tie embedding weights with the language head.
        mlp_hidden: Hidden dimension of the language head MLP.
        max_seq_len: Maximum supported sequence length.
    """

    vocab_size: int = 32000
    d_model: int = 512
    d_state: int = 128
    num_scales: int = 8
    scale_min: int = 256
    scale_factor: int = 2
    rope_base: float = 10000.0
    dropout: float = 0.1
    use_input_gate: bool = True
    tie_embeddings: bool = False
    mlp_hidden: int = 2048
    max_seq_len: int = 32768

    def __post_init__(self) -> None:
        """Validate configuration parameters after initialization."""
        if not isinstance(self.vocab_size, int) or self.vocab_size <= 0:
            raise ValueError(
                f"vocab_size must be a positive integer, got {self.vocab_size}"
            )

        if not isinstance(self.d_model, int) or self.d_model <= 0:
            raise ValueError(
                f"d_model must be a positive integer, got {self.d_model}"
            )

        if not isinstance(self.d_state, int) or self.d_state <= 0:
            raise ValueError(
                f"d_state must be a positive integer, got {self.d_state}"
            )

        if not isinstance(self.num_scales, int) or self.num_scales < 1:
            raise ValueError(
                f"num_scales must be at least 1, got {self.num_scales}"
            )

        if not isinstance(self.scale_min, int) or self.scale_min < 1:
            raise ValueError(
                f"scale_min must be a positive integer, got {self.scale_min}"
            )

        if not isinstance(self.scale_factor, int) or self.scale_factor < 2:
            raise ValueError(
                f"scale_factor must be an integer >= 2, got {self.scale_factor}"
            )

        if not isinstance(self.dropout, (int, float)) or not (0.0 <= self.dropout < 1.0):
            raise ValueError(
                f"dropout must be in [0.0, 1.0), got {self.dropout}"
            )

        if not isinstance(self.mlp_hidden, int) or self.mlp_hidden <= 0:
            raise ValueError(
                f"mlp_hidden must be a positive integer, got {self.mlp_hidden}"
            )

        if not isinstance(self.max_seq_len, int) or self.max_seq_len < 1:
            raise ValueError(
                f"max_seq_len must be a positive integer, got {self.max_seq_len}"
            )

    @property
    def scale_lengths(self) -> list[int]:
        """Compute window lengths for each scale.

        Returns a list of K scale lengths where L_k = scale_min * scale_factor^(k-1)
        for k = 1 to num_scales.
        """
        return [
            self.scale_min * (self.scale_factor ** (k - 1))
            for k in range(1, self.num_scales + 1)
        ]
