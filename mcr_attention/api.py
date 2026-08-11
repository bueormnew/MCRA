# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""High-level API for MCR-Attention V4.0.

User-friendly functions for creating, training, saving, loading, and
generating with MCR-Attention models. The V4 :class:`Trainer` trains with a
**causal, multi-position** objective (a training signal at every position),
cosine learning-rate decay, optional mixed precision, and selective weight
decay — all while keeping the model's linear-cost philosophy.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn

from mcr_attention.config import MCRConfig
from mcr_attention.model import MCRModel


def _detect_device() -> str:
    """Auto-detect the best available device (cuda > mps > cpu)."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _detect_arch(config_dict: dict) -> str:
    """Detect the checkpoint architecture: ``"v2"`` or ``"v4"``.

    * ``arch_version`` starting with ``"2"`` -> V2 (legacy class, bit-exact).
    * ``arch_version`` starting with ``"3"`` -> V3 checkpoint: loads into the
      V4 model with an automatic in-memory weight migration (math-identical).
    * anything else / ``arch_version`` >= 4 -> V4 (native).
    * Truly legacy V2 checkpoints have neither ``arch_version`` nor
      ``num_layers`` -> V2.
    """
    ver = str(config_dict.get("arch_version", ""))
    if ver.startswith("2"):
        return "v2"
    if ver.startswith("3"):
        return "v3"
    if ver:
        return "v4"
    return "v2" if "num_layers" not in config_dict else "v4"


# --------------------------------------------------------------------------- configs


@dataclass
class GenerationConfig:
    """Configuration for text generation.

    Attributes:
        max_tokens: Maximum number of tokens to generate.
        temperature: Sampling temperature (<1 sharper, >1 flatter, 0 = greedy).
        top_k: Top-k filtering (0 = disabled).
        top_p: Nucleus sampling threshold (1.0 = disabled).
        repetition_penalty: Penalty for repeated tokens (1.0 = disabled).
        seed: Optional random seed for reproducibility.
    """

    max_tokens: int = 100
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: int | None = None


@dataclass
class TrainingConfig:
    """Configuration for training.

    Attributes:
        learning_rate: Peak learning rate for AdamW (after warmup).
        min_lr: Minimum learning rate at the end of cosine decay.
        weight_decay: Weight decay applied to matrix weights only (biases,
            norms, embeddings and ``lambda_param`` are excluded).
        max_grad_norm: Maximum gradient norm for clipping.
        batch_size: Number of sequences per step.
        num_steps: Total training steps (takes precedence over num_epochs).
        num_epochs: Optional epoch count (used if num_steps is None).
        warmup_steps: Linear warmup steps before cosine decay.
        lr_schedule: ``"cosine"`` or ``"constant"``.
        label_smoothing: Cross-entropy label smoothing.
        use_amp: Enable mixed-precision autocast on CUDA.
        grad_accum_steps: Gradient accumulation steps (effective batch =
            batch_size * grad_accum_steps).
        log_interval: Log metrics every N steps.
        save_interval: Save checkpoint every N steps.
        save_dir: Directory to save checkpoints (None = no saving).
        device: ``"auto"``, ``"cpu"``, ``"cuda"`` or ``"mps"``.
    """

    learning_rate: float = 5e-4
    min_lr: float = 0.0
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    batch_size: int = 16
    num_steps: int | None = 1000
    num_epochs: int | None = None
    warmup_steps: int = 100
    lr_schedule: str = "cosine"
    label_smoothing: float = 0.0
    use_amp: bool = True
    grad_accum_steps: int = 1
    log_interval: int = 50
    save_interval: int = 500
    save_dir: str | None = None
    device: str = "auto"
    compile: bool = False  # torch.compile the model (best on GPU; CPU supported too)


# --------------------------------------------------------------------------- trainer


def _build_param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Separate parameters into decay / no-decay groups."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            name.endswith("bias")
            or "norm" in name
            or "embed" in name
            or name.endswith("lambda_param")
            or p.ndim < 2
        ):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


class Trainer:
    """High-level trainer for MCR-Attention models.

    Features: AdamW with parameter-group selective weight decay, warmup +
    cosine LR decay (or constant), optional mixed precision, gradient
    clipping, gradient accumulation, periodic checkpointing, evaluation and
    step callbacks, and causal multi-position cross-entropy.
    """

    def __init__(self, model: nn.Module, config: TrainingConfig | None = None) -> None:
        self.config = config or TrainingConfig()
        self.device = (
            _detect_device() if self.config.device == "auto" else self.config.device
        )
        self.model = model.to(self.device)
        if self.config.compile:
            try:
                self.model = torch.compile(self.model)
            except Exception as e:  # pragma: no cover - environment dependent
                print(f"Warning: torch.compile failed, training uncompiled: {e}")
        self.optimizer = torch.optim.AdamW(
            _build_param_groups(self.model, self.config.weight_decay),
            lr=self.config.learning_rate,
        )
        self.use_amp = self.config.use_amp and self.device == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self._step = 0
        self._total_steps = self.config.num_steps or 0

    def _total_for_schedule(self) -> int:
        return self._total_steps or 1

    def _get_lr(self, step: int) -> float:
        base, warm = self.config.learning_rate, max(self.config.warmup_steps, 1)
        if step < warm:
            return base * step / warm
        if self.config.lr_schedule != "cosine":
            return base
        progress = min(1.0, (step - warm) / max(1, self._total_for_schedule() - warm))
        return self.config.min_lr + 0.5 * (base - self.config.min_lr) * (1.0 + math.cos(math.pi * progress))

    def _update_lr(self, step: int) -> None:
        lr = self._get_lr(step)
        for g in self.optimizer.param_groups:
            g["lr"] = lr

    def _compute_loss(
        self, logits: torch.Tensor, input_ids: torch.Tensor, targets: torch.Tensor | None
    ) -> torch.Tensor:
        """Causal multi-position cross-entropy from [B, N, vocab] logits."""
        if targets is None:
            # Auto-shift: predict token t+1 from positions 0..N-2.
            pred = logits[:, :-1, :]
            tgt = input_ids[:, 1:]
        elif targets.dim() == 1:
            # Single-target (V2-style): use the last position's prediction.
            return nn.functional.cross_entropy(
                logits[:, -1, :],
                targets,
                label_smoothing=self.config.label_smoothing,
            )
        else:
            pred = logits[:, :-1, :]
            tgt = targets[:, 1:]
        return nn.functional.cross_entropy(
            pred.reshape(-1, pred.size(-1)),
            tgt.reshape(-1),
            label_smoothing=self.config.label_smoothing,
        )

    def fit(
        self,
        data_fn: Callable,
        eval_fn: Callable | None = None,
        callbacks: list[Callable] | None = None,
    ) -> dict:
        """Train the model.

        Args:
            data_fn: Returns either ``input_ids [B, N]`` (targets are
                auto-shifted) or ``(input_ids [B, N], targets [B, N])`` /
                ``(input_ids [B, N], targets [B])``. Tensors may be on CPU.
            eval_fn: Optional ``eval_fn(model) -> dict`` called every
                ``save_interval``.
            callbacks: Optional ``callback(step, loss, model)`` callables.

        Returns:
            Dict with ``final_loss``, ``total_steps``, ``total_time``,
            ``eval_results``.
        """
        self.model.train()
        # Resolve num_steps (num_epochs not supported without a known dataset
        # size; num_steps is required for the schedule).
        num_steps = self.config.num_steps or 1000
        self._total_steps = num_steps
        eval_results: list[dict] = []
        start_time = time.time()
        last_loss = 0.0
        accum = max(1, self.config.grad_accum_steps)

        for step in range(1, num_steps + 1):
            self._step = step
            self._update_lr(step)

            batch = data_fn()
            if isinstance(batch, (tuple, list)):
                input_ids, targets = batch
            else:
                input_ids, targets = batch, None
            input_ids = input_ids.to(self.device)
            if targets is not None:
                targets = targets.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=self.use_amp):
                logits = self.model(input_ids)
                loss = self._compute_loss(logits, input_ids, targets) / accum

            self.scaler.scale(loss).backward()

            if step % accum == 0 or step == num_steps:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            last_loss = loss.item() * accum

            if step % self.config.log_interval == 0 or step == 1:
                elapsed = time.time() - start_time
                lr = self.optimizer.param_groups[0]["lr"]
                print(
                    f"Step {step:>6d}/{num_steps} | Loss: {last_loss:.4f} | "
                    f"LR: {lr:.2e} | Time: {elapsed:.1f}s"
                )

            if callbacks:
                for cb in callbacks:
                    cb(step, last_loss, self.model)

            if self.config.save_interval and step % self.config.save_interval == 0:
                if self.config.save_dir:
                    save_model(
                        self.model,
                        os.path.join(self.config.save_dir, f"checkpoint-{step}"),
                        metadata={"step": step, "loss": last_loss},
                    )
                if eval_fn:
                    res = eval_fn(self.model)
                    eval_results.append({"step": step, **res})
                    print(f"  Eval @ step {step}: {res}")

        return {
            "final_loss": last_loss,
            "total_steps": num_steps,
            "total_time": time.time() - start_time,
            "eval_results": eval_results,
        }

    def evaluate(self, eval_fn: Callable, num_batches: int = 10) -> dict:
        """Run ``eval_fn(model)`` in eval mode (num_batches kept for API compat)."""
        self.model.eval()
        with torch.no_grad():
            result = eval_fn(self.model)
        self.model.train()
        return result


# --------------------------------------------------------------------------- model lifecycle


def create_model(config: MCRConfig | None = None, **kwargs) -> MCRModel:
    """Create a new V4 MCR-Attention model.

    Pass either a :class:`MCRConfig` or keyword arguments.
    """
    if config is None:
        config = MCRConfig(**kwargs)
    elif kwargs:
        config_dict = {f.name: getattr(config, f.name) for f in config.__dataclass_fields__.values()}
        config_dict.update(kwargs)
        config = MCRConfig(**config_dict)
    return MCRModel(config)


def save_model(
    model: nn.Module,
    path: str,
    config: MCRConfig | None = None,
    metadata: dict | None = None,
) -> None:
    """Save model + config + optional metadata to a directory."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    if config is None:
        config = getattr(model, "config", None)
    if config is None:  # torch.compile wraps the model; unwrap for attributes
        config = getattr(getattr(model, "_orig_mod", None), "config", None)
    if config is None:
        raise ValueError("No config provided and model has no .config attribute.")

    with open(path / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(config), f, indent=2)

    torch.save(model.state_dict(), path / "model.pt")

    if metadata is not None:
        with open(path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)


def load_model(path: str, device: str = "cpu") -> nn.Module:
    """Load a model, auto-detecting V2 / V3 / V4 from the saved config.

    * V2 checkpoints -> the legacy V2 class (bit-exact original behavior).
    * V3 checkpoints -> :class:`MCRModel` (V4) with an automatic in-memory
      weight migration. The V3 and V4 architectures compute the same math, so
      the loaded model behaves identically to the saved V3 model.
    * V4 checkpoints -> :class:`MCRModel` directly.
    """
    path = Path(path)
    if device == "auto":
        device = _detect_device()

    config_path = path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found at {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        config_dict = json.load(f)

    config = MCRConfig(**config_dict)
    arch = _detect_arch(config_dict)

    if arch == "v2":
        from mcr_attention.legacy import MCRAttentionModelV2

        model = MCRAttentionModelV2(config)
    else:
        from mcr_attention.compat import _load_v4_state_dict

        model = MCRModel(config)

    weights_path = path / "model.pt"
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found at {weights_path}")
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    if arch == "v3":
        from mcr_attention.compat import _v3_to_v4_state_dict

        state_dict = _v3_to_v4_state_dict(state_dict, config)
        print(f"  [load_model] V3 checkpoint detected — migrated to V4 weights "
              f"(identical math). arch_version={config.arch_version}")
    elif arch == "v4":
        state_dict = _load_v4_state_dict(state_dict, config)
    # RoPE inv_freq is deterministic from config; old checkpoints (V3, or V4
    # saved before it became persistent) may lack the key — inject it.
    if "embedding.rope.inv_freq" not in state_dict:
        state_dict["embedding.rope.inv_freq"] = model.embedding.rope.inv_freq.detach()
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


# --------------------------------------------------------------------------- generation


@torch.no_grad()
def generate(
    model: nn.Module,
    prompt: list[int],
    config: GenerationConfig | None = None,
    **kwargs,
) -> list[int]:
    """Generate tokens from a prompt via O(1)-per-token streaming.

    Supports temperature, top-k, top-p and repetition penalty.
    """
    if config is None:
        config = GenerationConfig(**kwargs)
    elif kwargs:
        for k, v in kwargs.items():
            if hasattr(config, k):
                setattr(config, k, v)

    if config.seed is not None:
        torch.manual_seed(config.seed)

    model.eval()
    device = next(model.parameters()).device
    generated: list[int] = []
    all_tokens = list(prompt)

    states = model.init_stream_states(batch_size=1)
    states = _states_to_device(states, device)

    logits = None
    for pos, token_id in enumerate(prompt):
        logits, states = model.stream_step(torch.tensor([[token_id]], device=device), states, pos)
    if logits is None:
        logits, states = model.stream_step(torch.tensor([[0]], device=device), states, 0)

    for i in range(config.max_tokens):
        nxt = logits.squeeze(0).clone()

        if config.repetition_penalty != 1.0 and all_tokens:
            prev = torch.tensor(list(set(all_tokens)), device=device, dtype=torch.long)
            penalty = torch.where(nxt[prev] > 0, 1.0 / config.repetition_penalty, config.repetition_penalty)
            nxt[prev] = nxt[prev] * penalty

        if config.temperature <= 0:
            next_token = nxt.argmax().item()
        else:
            nxt = nxt / config.temperature
            if config.top_k > 0:
                nxt = _top_k_filter(nxt, config.top_k)
            if config.top_p < 1.0:
                nxt = _top_p_filter(nxt, config.top_p)
            probs = torch.softmax(nxt, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()

        generated.append(next_token)
        all_tokens.append(next_token)
        logits, states = model.stream_step(
            torch.tensor([[next_token]], device=device), states, position=len(prompt) + i
        )

    return generated


def _states_to_device(states, device):
    """Move streaming states to a device.

    V4 states are a flat list of ``[K, B, d_state]`` tensors (one per layer);
    V2 legacy states are a list of ``[B, d_state]`` tensors. Both are handled
    by the same branch.
    """
    if not states:
        return states
    return [s.to(device) for s in states]


def _top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    if k >= logits.size(-1):
        return logits
    values, _ = torch.topk(logits, k)
    return torch.where(logits >= values[-1], logits, torch.full_like(logits, float("-inf")))


def _top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    sorted_mask = cumulative_probs - torch.softmax(sorted_logits, dim=-1) >= p
    sorted_logits[sorted_mask] = float("-inf")
    result = torch.full_like(logits, float("-inf"))
    result.scatter_(0, sorted_indices, sorted_logits)
    return result
