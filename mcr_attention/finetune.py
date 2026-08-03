# SPDX-License-Identifier: BUEORM-MCR-CRL-1.0
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# BUEORM MCR-Attention Community & Research License v1.0 - Non-commercial use only.
# Contact: dalusx64@gmail.com | GitHub: bueormnew
"""Fine-tuning utilities for MCR-Attention models.

Provides tools for adapting pretrained MCR-Attention models to new tasks
with support for selective layer freezing and fine-tuning specific components.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

from mcr_attention.config import MCRAttentionConfig
from mcr_attention.model import MCRAttentionModel
from mcr_attention.api import save_model, _detect_device


@dataclass
class FinetuneConfig:
    """Configuration for fine-tuning.

    Attributes:
        learning_rate: Learning rate (typically lower than pretraining).
        weight_decay: Weight decay (L2 regularization).
        max_grad_norm: Maximum gradient norm for clipping.
        batch_size: Number of sequences per step.
        num_steps: Total fine-tuning steps.
        freeze_embeddings: Whether to freeze the embedding layer.
        freeze_memory: Whether to freeze recurrent memory scales.
        freeze_router: Whether to freeze the attention router.
        lora_rank: LoRA rank (0 = disabled, future feature).
        log_interval: Log metrics every N steps.
        device: Device string ("auto", "cpu", "cuda", "mps").
    """

    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    batch_size: int = 8
    num_steps: int = 500
    freeze_embeddings: bool = False
    freeze_memory: bool = False
    freeze_router: bool = False
    lora_rank: int = 0
    log_interval: int = 50
    device: str = "auto"


def freeze_layers(model: MCRAttentionModel, config: FinetuneConfig) -> None:
    """Freeze specified layers for fine-tuning.

    Sets requires_grad=False on parameters belonging to frozen components.
    After calling this, only unfrozen parameters will be updated by the optimizer.

    Args:
        model: The MCR-Attention model.
        config: FinetuneConfig specifying which layers to freeze.
    """
    if config.freeze_embeddings:
        for param in model.embedding.parameters():
            param.requires_grad = False

    if config.freeze_memory:
        for param in model.memory.parameters():
            param.requires_grad = False

    if config.freeze_router:
        for param in model.router.parameters():
            param.requires_grad = False


def unfreeze_all(model: MCRAttentionModel) -> None:
    """Unfreeze all parameters in the model.

    Restores requires_grad=True on all parameters, undoing any
    previous freeze operations.

    Args:
        model: The MCR-Attention model.
    """
    for param in model.parameters():
        param.requires_grad = True


def freeze_all_except(model: MCRAttentionModel, module_names: list[str]) -> None:
    """Freeze all parameters except those in specified modules.

    Useful for fine-tuning only specific components (e.g., just the head).

    Args:
        model: The MCR-Attention model.
        module_names: List of top-level module attribute names to keep unfrozen
            (e.g., ["head"], ["router", "head"]).
    """
    # First freeze everything
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze specified modules
    for name in module_names:
        module = getattr(model, name, None)
        if module is not None:
            for param in module.parameters():
                param.requires_grad = True


def get_trainable_params(model: MCRAttentionModel) -> dict:
    """Get summary of trainable vs frozen parameters.

    Args:
        model: The MCR-Attention model.

    Returns:
        Dict with:
            - total_params: Total parameter count.
            - trainable_params: Number of trainable parameters.
            - frozen_params: Number of frozen parameters.
            - trainable_pct: Percentage of trainable parameters.
            - by_module: Dict mapping module names to (trainable, total) counts.
    """
    total = 0
    trainable = 0
    by_module: dict[str, tuple[int, int]] = {}

    for name, module in model.named_children():
        mod_total = sum(p.numel() for p in module.parameters())
        mod_trainable = sum(
            p.numel() for p in module.parameters() if p.requires_grad
        )
        by_module[name] = (mod_trainable, mod_total)
        total += mod_total
        trainable += mod_trainable

    return {
        "total_params": total,
        "trainable_params": trainable,
        "frozen_params": total - trainable,
        "trainable_pct": 100.0 * trainable / max(total, 1),
        "by_module": by_module,
    }


def finetune(
    model: MCRAttentionModel,
    data_fn: Callable,
    config: FinetuneConfig | None = None,
    save_path: str | None = None,
) -> dict:
    """Fine-tune a pretrained model on new data.

    Applies layer freezing per config, trains only unfrozen parameters,
    and optionally saves the fine-tuned model.

    Args:
        model: Pretrained MCR-Attention model.
        data_fn: Callable returning (input_ids [B, N], targets [B]) batches.
            Called as data_fn() each step. Tensors should be on CPU.
        config: Fine-tuning configuration. Uses defaults if None.
        save_path: Optional path to save the fine-tuned model after training.

    Returns:
        Dict with training stats:
            - final_loss: Last recorded loss value.
            - num_steps: Total steps completed.
            - total_time: Wall clock time in seconds.
            - trainable_params: Number of trainable parameters.
            - frozen_params: Number of frozen parameters.
    """
    if config is None:
        config = FinetuneConfig()

    device = _detect_device() if config.device == "auto" else config.device
    model = model.to(device)

    # Apply layer freezing
    freeze_layers(model, config)

    # Report parameter status
    param_info = get_trainable_params(model)
    print(f"Fine-tuning MCR-Attention model")
    print(f"  Trainable params: {param_info['trainable_params']:,} "
          f"({param_info['trainable_pct']:.1f}%)")
    print(f"  Frozen params:    {param_info['frozen_params']:,}")
    print(f"  Device: {device}")
    print(f"  Steps: {config.num_steps}, LR: {config.learning_rate}")
    print("-" * 50)

    # Only optimize trainable parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError(
            "No trainable parameters! All layers are frozen. "
            "Adjust FinetuneConfig freeze settings."
        )

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    model.train()
    start_time = time.time()
    last_loss = 0.0

    for step in range(1, config.num_steps + 1):
        input_ids, targets = data_fn()
        input_ids = input_ids.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(input_ids)
        loss = nn.functional.cross_entropy(logits, targets)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(trainable_params, config.max_grad_norm)
        optimizer.step()

        last_loss = loss.item()

        if step % config.log_interval == 0 or step == 1:
            elapsed = time.time() - start_time
            print(
                f"Step {step:>5d}/{config.num_steps} | "
                f"Loss: {last_loss:.4f} | "
                f"Time: {elapsed:.1f}s"
            )

    total_time = time.time() - start_time
    print("-" * 50)
    print(f"Fine-tuning complete. Final loss: {last_loss:.4f}, Time: {total_time:.1f}s")

    # Save if requested
    if save_path:
        save_model(
            model,
            save_path,
            metadata={
                "finetuned": True,
                "num_steps": config.num_steps,
                "final_loss": last_loss,
                "frozen_embeddings": config.freeze_embeddings,
                "frozen_memory": config.freeze_memory,
                "frozen_router": config.freeze_router,
            },
        )
        print(f"Saved fine-tuned model to: {save_path}")

    return {
        "final_loss": last_loss,
        "num_steps": config.num_steps,
        "total_time": total_time,
        "trainable_params": param_info["trainable_params"],
        "frozen_params": param_info["frozen_params"],
    }
