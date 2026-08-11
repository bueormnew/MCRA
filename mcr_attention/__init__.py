# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
# Commercial use is permitted under AGPL-3.0-or-later (or a compatible license).
"""MCR-Attention V4.0: Multi-Scale Compressed Recurrent Attention Model.

A PyTorch library for building, training, and deploying autoregressive
language models that replace quadratic self-attention with **K multi-scale
linear recurrences** (unbounded soft windows that compress the whole context
into K memory vectors) and a tiny **1xK attention router**. Linear cost
everywhere: O(N) training, O(1) per-token streaming inference, and
**unbounded context** via chunked state-carry forwards.

Quick Start:
    from mcr_attention import MCRConfig, MCRAttention, create_model

    model = create_model(vocab_size=32000, d_model=512, num_layers=6)

    from mcr_attention import Trainer
    from mcr_attention.api import TrainingConfig
    trainer = Trainer(model, TrainingConfig(num_steps=1000))
    trainer.fit(data_fn)

    from mcr_attention import save_model, load_model
    save_model(model, "my_model/")
    model = load_model("my_model/")

    from mcr_attention.api import generate
    tokens = generate(model, prompt=[1, 2, 3], max_tokens=100)

V4 highlights vs V3 (same math, much faster + unbounded):
    * Hierarchical chunked scan in fp32 (was float64 cumsum) — O(N), ~2x+
      faster scans, no numerical-regime limits.
    * Batched multi-scale memory: all K scales in one einsum + one scan.
    * Fused SwiGLU (single [2h, d] projection).
    * ``MCRModel.forward_chunked`` — arbitrarily long contexts with bounded
      memory, mathematically identical to the full-sequence forward.
    * V3 checkpoints load automatically (pure weight reshape, math-identical).

Author:  Gerson Fabian Buenahora Ormaza (BUEORM)
License: GNU AGPL-3.0-or-later
GitHub:  https://github.com/bueormnew/MCRA
"""

__version__ = "4.1.0"
__author__ = "Gerson Fabian Buenahora Ormaza (BUEORM)"
__email__ = "dalusx64@gmail.com"
__license__ = "AGPL-3.0-or-later"

from mcr_attention.config import MCRConfig, MCRAttentionConfig
from mcr_attention.model import MCRModel, MCRAttentionModel
from mcr_attention.api import (
    Trainer,
    GenerationConfig,
    TrainingConfig,
    create_model,
    load_model,
    save_model,
    generate,
)
from mcr_attention.legacy import MCRAttentionModelV2
from mcr_attention.compat import (
    convert_v2_to_v3,
    convert_v2_to_v4,
    convert_v3_to_v4,
    migrate_v2_to_v3,
    migrate_v2_to_v4,
)

# Backward-friendly aliases.
MCRAttention = MCRModel

__all__ = [
    # Core
    "MCRConfig",
    "MCRAttentionConfig",
    "MCRModel",
    "MCRAttentionModel",
    "MCRAttention",
    "MCRAttentionModelV2",
    # Training / API
    "create_model",
    "load_model",
    "save_model",
    "Trainer",
    "TrainingConfig",
    "GenerationConfig",
    "generate",
    # Compatibility
    "convert_v2_to_v3",
    "convert_v2_to_v4",
    "convert_v3_to_v4",
    "migrate_v2_to_v3",
    "migrate_v2_to_v4",
    # HuggingFace (lazy — requires mcr-attention[hf])
    "MCRForCausalLM",
    "MCRPretrainedConfig",
    "MCRAttentionForHF",
    "push_to_hub",
    "from_pretrained",
    # Metadata
    "__version__",
    "__author__",
    "__license__",
]


def __getattr__(name: str):
    """Lazy-load optional HuggingFace symbols (avoid hard transformers dependency)."""
    _hf_exports = {"MCRForCausalLM", "MCRPretrainedConfig", "MCRAttentionForHF", "push_to_hub", "from_pretrained"}
    if name in _hf_exports:
        from mcr_attention import hf as _hf_module

        return getattr(_hf_module, name)
    raise AttributeError(f"module 'mcr_attention' has no attribute {name!r}")
