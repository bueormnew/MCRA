# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Fine-tuning utilities for MCR-Attention V3.0.

Selective layer freezing and parameter-efficient fine-tuning hooks, with the
same causal multi-position objective as :class:`~mcr_attention.api.Trainer`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

from mcr_attention.api import _build_param_groups, _detect_device, save_model


@dataclass
class FinetuneConfig:
    """Configuration for fine-tuning.

    Attributes:
        learning_rate: Learning rate (typically lower than pretraining).
        weight_decay: Weight decay (matrices only).
        max_grad_norm: Maximum gradient norm for clipping.
        batch_size: Sequences per step.
        num_steps: Total fine-tuning steps.
        freeze_embeddings: Freeze the embedding layer.
        freeze_memory: Freeze all block memories.
        freeze_router: Freeze all block routers.
        freeze_ffn: Freeze all block feed-forward networks.
        log_interval: Log metrics every N steps.
        device: ``"auto"``/``"cpu"``/``"cuda"``/``"mps"``.
    """

    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    batch_size: int = 8
    num_steps: int = 500
    freeze_embeddings: bool = False
    freeze_memory: bool = False
    freeze_router: bool = False
    freeze_ffn: bool = False
    log_interval: int = 50
    device: str = "auto"


def freeze_layers(model: nn.Module, config: FinetuneConfig) -> None:
    """Freeze components per config (works on V3 block models and V2 models)."""
    if config.freeze_embeddings and hasattr(model, "embedding"):
        for p in model.embedding.parameters():
            p.requires_grad = False

    def _freeze_blocks(attr: str, predicate):
        blocks = getattr(model, "blocks", None)
        if blocks is not None:
            for blk in blocks:
                if hasattr(blk, attr):
                    for p in getattr(blk, attr).parameters():
                        p.requires_grad = predicate
        else:  # V2 model: memory/router are top-level
            mod = getattr(model, attr, None)
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad = predicate

    if config.freeze_memory:
        _freeze_blocks("memory", False)
    if config.freeze_router:
        _freeze_blocks("router", False)
    if config.freeze_ffn:
        _freeze_blocks("ffn", False)


def unfreeze_all(model: nn.Module) -> None:
    """Restore ``requires_grad=True`` on all parameters."""
    for p in model.parameters():
        p.requires_grad = True


def freeze_all_except(model: nn.Module, module_names: list[str]) -> None:
    """Freeze everything except the listed top-level module attribute names."""
    for p in model.parameters():
        p.requires_grad = False
    for name in module_names:
        module = getattr(model, name, None)
        if module is not None:
            for p in module.parameters():
                p.requires_grad = True


def get_trainable_params(model: nn.Module) -> dict:
    """Summarize trainable vs frozen parameters (per top-level module)."""
    total = trainable = 0
    by_module: dict[str, tuple[int, int]] = {}
    for name, module in model.named_children():
        mod_total = sum(p.numel() for p in module.parameters())
        mod_trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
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
    model: nn.Module,
    data_fn: Callable,
    config: FinetuneConfig | None = None,
    save_path: str | None = None,
) -> dict:
    """Fine-tune a pretrained model on new data with selective freezing."""
    if config is None:
        config = FinetuneConfig()
    device = _detect_device() if config.device == "auto" else config.device
    model = model.to(device)
    freeze_layers(model, config)

    info = get_trainable_params(model)
    print("Fine-tuning MCR-Attention model")
    print(f"  Trainable params: {info['trainable_params']:,} ({info['trainable_pct']:.1f}%)")
    print(f"  Frozen params:    {info['frozen_params']:,}")
    print(f"  Device: {device} | Steps: {config.num_steps} | LR: {config.learning_rate}")
    print("-" * 50)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("No trainable parameters! Adjust FinetuneConfig freeze settings.")

    optimizer = torch.optim.AdamW(
        _build_param_groups(model, config.weight_decay), lr=config.learning_rate
    )
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model.train()
    start = time.time()
    last_loss = 0.0
    for step in range(1, config.num_steps + 1):
        batch = data_fn()
        input_ids, targets = (batch if isinstance(batch, (tuple, list)) else (batch, None))
        input_ids = input_ids.to(device)
        if targets is not None:
            targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=use_amp):
            logits = model(input_ids)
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
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable_params, config.max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        last_loss = loss.item()

        if step % config.log_interval == 0 or step == 1:
            print(f"Step {step:>5d}/{config.num_steps} | Loss: {last_loss:.4f} | Time: {time.time()-start:.1f}s")

    print("-" * 50)
    print(f"Fine-tuning complete. Final loss: {last_loss:.4f}, Time: {time.time()-start:.1f}s")

    if save_path:
        save_model(
            model,
            save_path,
            metadata={
                "finetuned": True,
                "num_steps": config.num_steps,
                "final_loss": last_loss,
                **{k: getattr(config, k) for k in
                   ("freeze_embeddings", "freeze_memory", "freeze_router", "freeze_ffn")},
            },
        )
        print(f"Saved fine-tuned model to: {save_path}")

    return {
        "final_loss": last_loss,
        "num_steps": config.num_steps,
        "total_time": time.time() - start,
        "trainable_params": info["trainable_params"],
        "frozen_params": info["frozen_params"],
    }
