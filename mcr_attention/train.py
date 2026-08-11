# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Standalone training utilities for MCR-Attention V4.0 (causal LM).

A lightweight, dependency-free training loop using the causal multi-position
objective (a training signal at every position). For a full-featured trainer
use :class:`mcr_attention.api.Trainer` instead.

Usage:
    python -m mcr_attention.train
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn as nn

from mcr_attention.config import MCRConfig
from mcr_attention.model import MCRModel


@dataclass
class TrainConfig:
    """Training hyperparameters for the standalone loop."""

    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    batch_size: int = 4
    seq_len: int = 256
    num_steps: int = 1000
    log_interval: int = 10
    device: str = "cpu"


def create_optimizer(model: MCRModel, train_config: TrainConfig) -> torch.optim.AdamW:
    """Create an AdamW optimizer over all model parameters."""
    return torch.optim.AdamW(
        model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay
    )


def train_step(
    model: MCRModel,
    optimizer: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    targets: torch.Tensor | None,
    max_grad_norm: float,
) -> float:
    """One causal multi-position training step.

    ``targets`` may be ``None`` (auto-shift from ``input_ids``), ``[B]``
    (single last-token target) or ``[B, N]`` (full shifted targets).
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(input_ids)  # [B, N, vocab]

    if targets is None:
        loss = nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)), input_ids[:, 1:].reshape(-1)
        )
    elif targets.dim() == 1:
        loss = nn.functional.cross_entropy(logits[:, -1, :], targets)
    else:
        loss = nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)), targets[:, 1:].reshape(-1)
        )

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    return loss.item()


def train(
    model_config: MCRConfig,
    train_config: TrainConfig,
    data_fn=None,
) -> MCRModel:
    """Run a simple causal-LM training loop on synthetic data if ``data_fn`` is None."""
    device = torch.device(train_config.device)
    model = MCRModel(model_config).to(device)
    model.train()
    optimizer = create_optimizer(model, train_config)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    print(f"Device: {device} | Batch: {train_config.batch_size} | Seq: {train_config.seq_len}")
    print(f"LR: {train_config.learning_rate} | Steps: {train_config.num_steps}")
    print("-" * 60)

    start = time.time()
    for step in range(1, train_config.num_steps + 1):
        if data_fn is not None:
            input_ids, targets = data_fn(
                train_config.batch_size, train_config.seq_len, model_config.vocab_size, device
            )
        else:
            tokens = torch.randint(
                0, model_config.vocab_size,
                (train_config.batch_size, train_config.seq_len + 1), device=device,
            )
            input_ids, targets = tokens[:, :-1], tokens[:, 1:]

        loss = train_step(model, optimizer, input_ids, targets, train_config.max_grad_norm)

        if step % train_config.log_interval == 0 or step == 1:
            print(f"Step {step:>6d}/{train_config.num_steps} | Loss: {loss:.4f} | "
                  f"Time: {time.time()-start:.1f}s")

    print("-" * 60)
    print(f"Training complete. Total time: {time.time()-start:.1f}s")
    return model


if __name__ == "__main__":
    model_config = MCRConfig(
        vocab_size=256, d_model=64, d_state=32, num_scales=3, num_layers=2,
        scale_min=16, scale_factor=2, dropout=0.0, mlp_hidden=0, ffn_hidden=0, max_seq_len=256,
    )
    train_config = TrainConfig(
        learning_rate=1e-3, batch_size=4, seq_len=32, num_steps=50, log_interval=10, device="cpu",
    )
    print("=" * 60)
    print("MCR-Attention V4.0 - Training Sanity Check")
    print("=" * 60)
    trained = train(model_config, train_config)
    print("Sanity check complete.")
