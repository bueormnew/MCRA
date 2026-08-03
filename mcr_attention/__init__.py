# SPDX-License-Identifier: BUEORM-MCR-CRL-1.0
# Copyright © 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# BUEORM MCR-Attention Community & Research License v1.0 — Non-commercial use only.
# Commercial use requires a separate written license. Contact: dalusx64@gmail.com
"""MCR-Attention V2.0: Multi-Scale Compressed Recurrent Attention Model.

A PyTorch library for building, training, and deploying language models
using multi-scale recurrent memories with adaptive attention routing.

Author:  Gerson Fabian Buenahora Ormaza (BUEORM)
License: BUEORM MCR-Attention Community & Research License v1.0
         Non-commercial use only. See LICENSE for full terms.
Contact: dalusx64@gmail.com
GitHub:  https://github.com/bueormnew/MCRA

Quick Start:
    from mcr_attention import MCRAttention, MCRConfig

    config = MCRConfig(vocab_size=32000, d_model=512)
    model = MCRAttention(config)

    # Train
    from mcr_attention import Trainer
    from mcr_attention.api import TrainingConfig
    trainer = Trainer(model, TrainingConfig(num_steps=1000))
    trainer.fit(data_fn)

    # Save/Load
    from mcr_attention import save_model, load_model
    save_model(model, "my_model/")
    model = load_model("my_model/")

    # Generate
    from mcr_attention.api import generate
    tokens = generate(model, prompt=[1, 2, 3], max_tokens=100)

    # HuggingFace Hub integration
    from mcr_attention.hf import MCRAttentionForHF, push_to_hub, from_pretrained
    push_to_hub(model, "username/my-mcr-model")
    model = from_pretrained("username/my-mcr-model")
"""

__version__ = "2.0.5"
__author__ = "Gerson Fabian Buenahora Ormaza (BUEORM)"
__email__ = "dalusx64@gmail.com"
__license__ = "BUEORM MCR-Attention Community & Research License v1.0"

from mcr_attention.config import MCRAttentionConfig as MCRConfig
from mcr_attention.model import MCRAttentionModel as MCRAttention
from mcr_attention.api import (
    create_model,
    load_model,
    save_model,
    Trainer,
    GenerationConfig,
)

__all__ = [
    # Core
    "MCRConfig",
    "MCRAttention",
    # API
    "create_model",
    "load_model",
    "save_model",
    "Trainer",
    "GenerationConfig",
    # HuggingFace integration (lazy — requires mcr-attention[hf])
    "MCRAttentionForHF",
    "push_to_hub",
    "from_pretrained",
    # Metadata
    "__version__",
    "__author__",
    "__license__",
]


def __getattr__(name: str):
    """Lazy-load HuggingFace symbols to avoid hard dependency on transformers/huggingface-hub."""
    _hf_exports = {"MCRAttentionForHF", "push_to_hub", "from_pretrained"}
    if name in _hf_exports:
        from mcr_attention import hf as _hf_module
        return getattr(_hf_module, name)
    raise AttributeError(f"module 'mcr_attention' has no attribute {name!r}")
