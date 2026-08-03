# SPDX-License-Identifier: BUEORM-MCR-CRL-1.0
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# BUEORM MCR-Attention Community & Research License v1.0 - Non-commercial use only.
# Contact: dalusx64@gmail.com | GitHub: bueormnew
"""High-level API for MCR-Attention models.

Provides user-friendly functions for creating, training, saving, loading,
and generating with MCR-Attention models.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn

from mcr_attention.config import MCRAttentionConfig
from mcr_attention.model import MCRAttentionModel


def _detect_device() -> str:
    """Auto-detect the best available device.

    Priority: cuda > mps > cpu.

    Returns:
        Device string suitable for torch.device().
    """
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class GenerationConfig:
    """Configuration for text generation.

    Attributes:
        max_tokens: Maximum number of tokens to generate.
        temperature: Sampling temperature (1.0 = normal, <1 = sharper, >1 = flatter).
        top_k: Top-k filtering (0 = disabled).
        top_p: Top-p / nucleus sampling threshold (1.0 = disabled).
        repetition_penalty: Penalty for repeated tokens (1.0 = no penalty).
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
        learning_rate: Learning rate for AdamW optimizer.
        weight_decay: Weight decay (L2 regularization).
        max_grad_norm: Maximum gradient norm for clipping.
        batch_size: Number of sequences per training step.
        num_epochs: Number of full passes over data (mutually exclusive with num_steps).
        num_steps: Total training steps (takes precedence over num_epochs).
        warmup_steps: Number of linear warmup steps.
        log_interval: Log metrics every N steps.
        save_interval: Save checkpoint every N steps.
        save_dir: Directory to save checkpoints (None = no saving).
        device: Device string ("auto", "cpu", "cuda", "mps").
    """

    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    batch_size: int = 16
    num_epochs: int | None = None
    num_steps: int | None = 1000
    warmup_steps: int = 100
    log_interval: int = 50
    save_interval: int = 500
    save_dir: str | None = None
    device: str = "auto"


class Trainer:
    """High-level trainer for MCR-Attention models.

    Supports AdamW with linear warmup, gradient clipping, periodic
    checkpointing, evaluation callbacks, and custom training callbacks.

    Args:
        model: The MCR-Attention model to train.
        config: Training configuration. Uses defaults if None.

    Example:
        trainer = Trainer(model, TrainingConfig(num_steps=1000))
        stats = trainer.fit(data_fn)
    """

    def __init__(
        self, model: MCRAttentionModel, config: TrainingConfig | None = None
    ) -> None:
        self.config = config or TrainingConfig()
        self.device = (
            _detect_device() if self.config.device == "auto" else self.config.device
        )
        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self._step = 0

    def _get_lr(self) -> float:
        """Compute learning rate with linear warmup."""
        if self._step < self.config.warmup_steps:
            return self.config.learning_rate * (self._step / max(self.config.warmup_steps, 1))
        return self.config.learning_rate

    def _update_lr(self) -> None:
        """Update optimizer learning rate based on current step."""
        lr = self._get_lr()
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def fit(
        self,
        data_fn: Callable,
        eval_fn: Callable | None = None,
        callbacks: list[Callable] | None = None,
    ) -> dict:
        """Train the model.

        Args:
            data_fn: Callable that returns (input_ids [B, N], targets [B]) batches.
                Called as data_fn() each step — should return tensors on CPU
                (they will be moved to device automatically).
            eval_fn: Optional evaluation function called at each save_interval.
                Called as eval_fn(model) and should return a dict of metrics.
            callbacks: Optional list of callback functions called each step as
                callback(step, loss, model).

        Returns:
            Dict with training statistics:
                - final_loss: Last recorded loss value.
                - total_steps: Number of steps completed.
                - total_time: Wall clock time in seconds.
                - eval_results: List of eval dicts (if eval_fn provided).
        """
        self.model.train()
        num_steps = self.config.num_steps or 1000
        eval_results: list[dict] = []
        start_time = time.time()
        last_loss = 0.0

        for step in range(1, num_steps + 1):
            self._step = step
            self._update_lr()

            # Get batch and move to device
            input_ids, targets = data_fn()
            input_ids = input_ids.to(self.device)
            targets = targets.to(self.device)

            # Forward
            self.optimizer.zero_grad()
            logits = self.model(input_ids)
            loss = nn.functional.cross_entropy(logits, targets)

            # Backward
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.max_grad_norm
            )
            self.optimizer.step()

            last_loss = loss.item()

            # Logging
            if step % self.config.log_interval == 0 or step == 1:
                elapsed = time.time() - start_time
                lr = self.optimizer.param_groups[0]["lr"]
                print(
                    f"Step {step:>6d}/{num_steps} | "
                    f"Loss: {last_loss:.4f} | "
                    f"LR: {lr:.2e} | "
                    f"Time: {elapsed:.1f}s"
                )

            # Callbacks
            if callbacks:
                for cb in callbacks:
                    cb(step, last_loss, self.model)

            # Checkpointing and evaluation
            if self.config.save_interval and step % self.config.save_interval == 0:
                if self.config.save_dir:
                    checkpoint_path = os.path.join(
                        self.config.save_dir, f"checkpoint-{step}"
                    )
                    save_model(
                        self.model,
                        checkpoint_path,
                        metadata={"step": step, "loss": last_loss},
                    )

                if eval_fn:
                    eval_result = eval_fn(self.model)
                    eval_results.append({"step": step, **eval_result})
                    print(f"  Eval @ step {step}: {eval_result}")

        total_time = time.time() - start_time
        return {
            "final_loss": last_loss,
            "total_steps": num_steps,
            "total_time": total_time,
            "eval_results": eval_results,
        }

    def evaluate(self, eval_fn: Callable, num_batches: int = 10) -> dict:
        """Run evaluation.

        Args:
            eval_fn: Evaluation function called as eval_fn(model).
                Should return a dict of metrics.
            num_batches: Unused (kept for API compatibility). The eval_fn
                controls how many batches to evaluate.

        Returns:
            Dict of evaluation metrics from eval_fn.
        """
        self.model.eval()
        with torch.no_grad():
            result = eval_fn(self.model)
        self.model.train()
        return result


def create_model(config: MCRAttentionConfig | None = None, **kwargs) -> MCRAttentionModel:
    """Create a new MCR-Attention model.

    Args:
        config: MCRAttentionConfig instance, or pass kwargs directly.
        **kwargs: Override config parameters (used if config is None,
            or merged into config if provided).

    Returns:
        Initialized MCRAttentionModel ready for training.

    Example:
        model = create_model(vocab_size=32000, d_model=512)
        model = create_model(MCRConfig(vocab_size=32000))
    """
    if config is None:
        config = MCRAttentionConfig(**kwargs)
    elif kwargs:
        # Merge kwargs into existing config
        config_dict = {
            f.name: getattr(config, f.name)
            for f in config.__dataclass_fields__.values()
        }
        config_dict.update(kwargs)
        config = MCRAttentionConfig(**config_dict)

    return MCRAttentionModel(config)


def save_model(
    model: MCRAttentionModel,
    path: str,
    config: MCRAttentionConfig | None = None,
    metadata: dict | None = None,
) -> None:
    """Save model to directory.

    Saves:
        - config.json: Model configuration parameters.
        - model.pt: Model state dict (weights).
        - metadata.json: Optional metadata (training info, etc.).

    Args:
        model: The MCR-Attention model to save.
        path: Directory to save to (created if doesn't exist).
        config: Config to save. Uses model.config if available and this is None.
        metadata: Optional dict of extra info to save alongside.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    # Resolve config
    if config is None:
        config = getattr(model, "config", None)
    if config is None:
        raise ValueError(
            "No config provided and model has no .config attribute. "
            "Pass config explicitly."
        )

    # Save config as JSON
    config_dict = asdict(config)
    with open(path / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2)

    # Save model weights
    torch.save(model.state_dict(), path / "model.pt")

    # Save metadata if provided
    if metadata is not None:
        with open(path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)


def load_model(path: str, device: str = "cpu") -> MCRAttentionModel:
    """Load model from directory.

    Expects the directory to contain:
        - config.json: Model configuration.
        - model.pt: Model state dict.

    Args:
        path: Directory containing config.json and model.pt.
        device: Device to load weights onto ("cpu", "cuda", "mps", or "auto").

    Returns:
        Loaded MCRAttentionModel ready for inference.

    Raises:
        FileNotFoundError: If config.json or model.pt not found.
    """
    path = Path(path)

    if device == "auto":
        device = _detect_device()

    # Load config
    config_path = path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found at {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config_dict = json.load(f)

    config = MCRAttentionConfig(**config_dict)

    # Create model
    model = MCRAttentionModel(config)

    # Load weights
    weights_path = path / "model.pt"
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found at {weights_path}")

    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model


def generate(
    model: MCRAttentionModel,
    prompt: list[int],
    config: GenerationConfig | None = None,
    **kwargs,
) -> list[int]:
    """Generate tokens from a prompt.

    Supports:
        - Temperature sampling
        - Top-k filtering
        - Top-p (nucleus) sampling
        - Repetition penalty

    Args:
        model: Trained MCR-Attention model.
        prompt: List of token IDs as context.
        config: Generation config, or pass kwargs directly.
        **kwargs: Override generation config parameters.

    Returns:
        List of generated token IDs (not including prompt).
    """
    if config is None:
        config = GenerationConfig(**kwargs)
    elif kwargs:
        # Merge kwargs
        for k, v in kwargs.items():
            if hasattr(config, k):
                setattr(config, k, v)

    # Set seed if specified
    if config.seed is not None:
        torch.manual_seed(config.seed)

    model.eval()
    device = next(model.parameters()).device

    generated: list[int] = []
    all_tokens = list(prompt)  # Track all tokens for repetition penalty

    # Initialize streaming states
    states = model.init_stream_states(batch_size=1)
    states = [s.to(device) for s in states]

    # Feed prompt through streaming to build state
    with torch.no_grad():
        logits = None
        for pos, token_id in enumerate(prompt):
            token_tensor = torch.tensor([[token_id]], device=device)
            logits, states = model.stream_step(token_tensor, states, position=pos)

        if logits is None:
            # Empty prompt — initialize with a dummy forward
            token_tensor = torch.tensor([[0]], device=device)
            logits, states = model.stream_step(token_tensor, states, position=0)

        # Generate tokens
        for i in range(config.max_tokens):
            next_token_logits = logits.squeeze(0).clone()  # [vocab_size]

            # Apply repetition penalty
            if config.repetition_penalty != 1.0:
                for prev_token in set(all_tokens):
                    if next_token_logits[prev_token] > 0:
                        next_token_logits[prev_token] /= config.repetition_penalty
                    else:
                        next_token_logits[prev_token] *= config.repetition_penalty

            # Apply temperature
            if config.temperature <= 0:
                # Greedy
                next_token = next_token_logits.argmax().item()
            else:
                next_token_logits = next_token_logits / config.temperature

                # Apply top-k filtering
                if config.top_k > 0:
                    next_token_logits = _top_k_filter(next_token_logits, config.top_k)

                # Apply top-p (nucleus) filtering
                if config.top_p < 1.0:
                    next_token_logits = _top_p_filter(next_token_logits, config.top_p)

                # Sample
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).item()

            generated.append(next_token)
            all_tokens.append(next_token)

            # Feed back
            token_tensor = torch.tensor([[next_token]], device=device)
            position = len(prompt) + i
            logits, states = model.stream_step(token_tensor, states, position=position)

    return generated


def _top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Filter logits to keep only top-k values, setting others to -inf.

    Args:
        logits: 1D tensor of logits [vocab_size].
        k: Number of top values to keep.

    Returns:
        Filtered logits with non-top-k set to -inf.
    """
    if k >= logits.size(-1):
        return logits
    values, _ = torch.topk(logits, k)
    min_value = values[-1]
    return torch.where(logits >= min_value, logits, torch.full_like(logits, float("-inf")))


def _top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Filter logits using nucleus (top-p) sampling.

    Keeps the smallest set of tokens whose cumulative probability
    exceeds p, setting all other logits to -inf.

    Args:
        logits: 1D tensor of logits [vocab_size].
        p: Cumulative probability threshold.

    Returns:
        Filtered logits.
    """
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)

    # Remove tokens with cumulative probability above the threshold
    # Shift right so we keep the first token that crosses the threshold
    sorted_mask = cumulative_probs - torch.softmax(sorted_logits, dim=-1) >= p
    sorted_logits[sorted_mask] = float("-inf")

    # Scatter back to original order
    result = torch.full_like(logits, float("-inf"))
    result.scatter_(0, sorted_indices, sorted_logits)
    return result
