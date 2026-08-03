# SPDX-License-Identifier: BUEORM-MCR-CRL-1.0
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# BUEORM MCR-Attention Community & Research License v1.0 - Non-commercial use only.
# Contact: dalusx64@gmail.com | GitHub: bueormnew
"""Training script for MCR-Attention V2.0 with causal language modeling objective.

This module provides a simple training loop for the MCR-Attention model.
It supports AdamW optimizer, gradient clipping, configurable hyperparameters,
and basic logging. Can be used as an importable module or run as a script.

Usage:
    python -m mcr_attention.train
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn as nn

from mcr_attention.config import MCRAttentionConfig
from mcr_attention.model import MCRAttentionModel


@dataclass
class TrainConfig:
    """Training hyperparameters.

    Attributes:
        learning_rate: Learning rate for AdamW optimizer.
        weight_decay: Weight decay (L2 regularization) for AdamW.
        max_grad_norm: Maximum gradient norm for clipping.
        batch_size: Number of sequences per training step.
        seq_len: Input sequence length (model sees seq_len tokens, predicts next).
        num_steps: Total number of training steps.
        log_interval: Log loss/metrics every N steps.
        device: Device to run training on ("cpu" or "cuda").
    """

    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    batch_size: int = 4
    seq_len: int = 256
    num_steps: int = 1000
    log_interval: int = 10
    device: str = "cpu"


def create_optimizer(
    model: MCRAttentionModel, train_config: TrainConfig
) -> torch.optim.AdamW:
    """Create AdamW optimizer for all learnable parameters.

    Args:
        model: The MCR-Attention model.
        train_config: Training configuration with lr and weight_decay.

    Returns:
        Configured AdamW optimizer.
    """
    return torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )


def train_step(
    model: MCRAttentionModel,
    optimizer: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    max_grad_norm: float,
) -> float:
    """Execute a single training step.

    Args:
        model: The model in training mode.
        optimizer: The optimizer.
        input_ids: Input token IDs of shape [B, seq_len].
        targets: Target token IDs of shape [B] (next token after input).
        max_grad_norm: Maximum gradient norm for clipping.

    Returns:
        Loss value as a float.
    """
    model.train()
    optimizer.zero_grad()

    # Forward pass: model predicts next token given input sequence
    logits = model(input_ids)  # [B, vocab_size]

    # Cross-entropy loss (logits are raw, no softmax)
    loss = nn.functional.cross_entropy(logits, targets)

    # Backward pass
    loss.backward()

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

    # Optimizer step
    optimizer.step()

    return loss.item()


def train(
    model_config: MCRAttentionConfig,
    train_config: TrainConfig,
    data_fn: callable | None = None,
) -> MCRAttentionModel:
    """Run the training loop.

    Args:
        model_config: Model architecture configuration.
        train_config: Training hyperparameters.
        data_fn: Optional callable that returns (input_ids, targets) tensors.
            If None, uses random synthetic data.

    Returns:
        The trained model.
    """
    device = torch.device(train_config.device)

    # Create model
    model = MCRAttentionModel(model_config).to(device)
    model.train()

    # Setup optimizer
    optimizer = create_optimizer(model, train_config)

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    print(f"Device: {device}")
    print(f"Batch size: {train_config.batch_size}, Seq len: {train_config.seq_len}")
    print(f"LR: {train_config.learning_rate}, Weight decay: {train_config.weight_decay}")
    print(f"Training for {train_config.num_steps} steps...")
    print("-" * 60)

    start_time = time.time()

    for step in range(1, train_config.num_steps + 1):
        # Get batch
        if data_fn is not None:
            input_ids, targets = data_fn(
                train_config.batch_size,
                train_config.seq_len,
                model_config.vocab_size,
                device,
            )
        else:
            # Default: random synthetic data
            # We need seq_len + 1 tokens: first seq_len as input, last as target
            tokens = torch.randint(
                0, model_config.vocab_size,
                (train_config.batch_size, train_config.seq_len + 1),
                device=device,
            )
            input_ids = tokens[:, :-1]  # [B, seq_len]
            targets = tokens[:, -1]     # [B]

        # Training step
        loss = train_step(model, optimizer, input_ids, targets, train_config.max_grad_norm)

        # Logging
        if step % train_config.log_interval == 0 or step == 1:
            elapsed = time.time() - start_time
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"Step {step:>6d}/{train_config.num_steps} | "
                f"Loss: {loss:.4f} | "
                f"LR: {lr:.2e} | "
                f"Time: {elapsed:.1f}s"
            )

    total_time = time.time() - start_time
    print("-" * 60)
    print(f"Training complete. Total time: {total_time:.1f}s")

    return model


def generate(
    model: MCRAttentionModel,
    prompt: list[int],
    max_tokens: int = 50,
    temperature: float = 1.0,
    device: str = "cpu",
) -> list[int]:
    """Generate tokens autoregressively using streaming mode.

    Args:
        model: Trained MCR-Attention model.
        prompt: List of token IDs as the initial context.
        max_tokens: Number of tokens to generate.
        temperature: Sampling temperature (1.0 = normal, <1 = sharper, >1 = flatter).
        device: Device to run generation on.

    Returns:
        List of generated token IDs (not including the prompt).
    """
    model.eval()
    dev = torch.device(device)
    model = model.to(dev)

    generated: list[int] = []
    states = model.init_stream_states(batch_size=1)
    states = [s.to(dev) for s in states]

    # Feed prompt through streaming to build up state
    with torch.no_grad():
        for pos, token_id in enumerate(prompt):
            token_tensor = torch.tensor([[token_id]], device=dev)
            logits, states = model.stream_step(token_tensor, states, position=pos)

        # Generate new tokens
        for i in range(max_tokens):
            # Sample from logits
            if temperature <= 0:
                next_token = logits.argmax(dim=-1).item()
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).item()

            generated.append(next_token)

            # Feed generated token back
            token_tensor = torch.tensor([[next_token]], device=dev)
            position = len(prompt) + i
            logits, states = model.stream_step(token_tensor, states, position=position)

    return generated


def _copy_task_data(
    batch_size: int, seq_len: int, vocab_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate data for a simple copy task.

    The model sees a sequence and must predict the first token as the "next" token.
    This is a simple sanity check that the model can memorize patterns.

    Args:
        batch_size: Number of sequences.
        seq_len: Length of input sequence.
        vocab_size: Size of vocabulary.
        device: Target device.

    Returns:
        Tuple of (input_ids [B, seq_len], targets [B]).
    """
    # Generate random sequences where target is the first token
    # This tests if the model can learn to "remember" the first token
    tokens = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    targets = tokens[:, 0]  # predict the first token
    return tokens, targets


if __name__ == "__main__":
    # Small model for sanity check
    model_config = MCRAttentionConfig(
        vocab_size=256,
        d_model=64,
        d_state=32,
        num_scales=3,
        scale_min=16,
        scale_factor=2,
        dropout=0.0,
        use_input_gate=True,
        mlp_hidden=128,
        max_seq_len=256,
    )

    train_config = TrainConfig(
        learning_rate=1e-3,
        weight_decay=0.01,
        max_grad_norm=1.0,
        batch_size=4,
        seq_len=32,
        num_steps=50,
        log_interval=10,
        device="cpu",
    )

    print("=" * 60)
    print("MCR-Attention V2.0 - Training Sanity Check")
    print("=" * 60)
    print()

    # Train on copy task
    print("Training on copy task (predict first token)...")
    trained_model = train(model_config, train_config, data_fn=_copy_task_data)

    # Test generation
    print()
    print("Testing generation (streaming mode)...")
    prompt_tokens = [1, 2, 3, 4, 5]
    generated_tokens = generate(
        trained_model, prompt=prompt_tokens, max_tokens=10, temperature=1.0
    )
    print(f"Prompt: {prompt_tokens}")
    print(f"Generated: {generated_tokens}")
    print()
    print("Sanity check complete.")
