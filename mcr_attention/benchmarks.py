# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Synthetic data generators for MCR-Attention benchmarks.

Provides three evaluation tasks from the spec:
- Copy: reproduce a pattern sequence token-by-token
- Needle retrieval: find a specific token in a long context
- Associative recall: memorize key-value pairs, recall value given key

Each generator produces (input_tokens, target) pairs suitable for
next-token prediction with the MCR-Attention model.
"""

from __future__ import annotations

import torch
import torch.nn as nn


# Reserve tokens 0..3 as special (pad, bos, eos, separator).
# Actual data tokens start at offset 4.
SPECIAL_TOKEN_OFFSET = 4
SEPARATOR_TOKEN = 3


def generate_copy_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate copy task data.

    Format: [pattern_tokens..., separator, copy_so_far..., ?]
    The target is the next token in the copy (i.e., the token at copy position
    len(copy_so_far) in the original pattern).

    The pattern length is (seq_len - 1) // 2 so that the separator and partial
    copy fit within seq_len tokens.

    Args:
        batch_size: Number of sequences to generate.
        seq_len: Total input sequence length.
        vocab_size: Size of the token vocabulary.
        seed: Optional RNG seed for reproducibility.

    Returns:
        input_tokens: [B, seq_len] — the input context.
        target: [B] — the next token to predict (next copy token).
    """
    if seq_len < 3:
        raise ValueError("seq_len must be at least 3 for copy task")

    rng = torch.Generator()
    if seed is not None:
        rng.manual_seed(seed)

    data_vocab = vocab_size - SPECIAL_TOKEN_OFFSET
    if data_vocab < 1:
        raise ValueError(
            f"vocab_size must be > {SPECIAL_TOKEN_OFFSET} to have data tokens"
        )

    # Pattern length: half of available space (minus separator)
    pattern_len = (seq_len - 1) // 2  # -1 for separator token

    # Generate random patterns from the data vocab range
    pattern = torch.randint(
        SPECIAL_TOKEN_OFFSET,
        SPECIAL_TOKEN_OFFSET + data_vocab,
        (batch_size, pattern_len),
        generator=rng,
    )

    # How many tokens of the copy have been revealed so far
    # copy_len can be 0..(pattern_len - 1); the target is pattern[copy_len]
    # We need: pattern_len + 1 (separator) + copy_len = seq_len
    # => copy_len = seq_len - pattern_len - 1
    copy_len = seq_len - pattern_len - 1

    if copy_len < 0:
        copy_len = 0
    if copy_len >= pattern_len:
        # Clamp: can't copy more than the pattern
        copy_len = pattern_len - 1

    # Build input: [pattern..., separator, copy_so_far...]
    separator = torch.full(
        (batch_size, 1), SEPARATOR_TOKEN, dtype=torch.long
    )
    copy_so_far = pattern[:, :copy_len]  # [B, copy_len]

    input_tokens = torch.cat([pattern, separator, copy_so_far], dim=1)

    # Pad or trim to exact seq_len
    if input_tokens.shape[1] < seq_len:
        pad = torch.zeros(
            batch_size, seq_len - input_tokens.shape[1], dtype=torch.long
        )
        input_tokens = torch.cat([input_tokens, pad], dim=1)
    else:
        input_tokens = input_tokens[:, :seq_len]

    # Target is the next token in the copy
    target = pattern[:, copy_len]  # [B]

    return input_tokens, target


def generate_needle_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate needle-in-haystack retrieval task.

    Format: [query_token, distractor_tokens..., needle_token, more_distractors..., query_token]
    The model sees query_token at position 0 followed by needle_token at some
    random position. The sequence ends with the query_token repeated. The target
    is the needle_token that appeared right after position 0's query_token.

    More precisely: the input is structured as
        [query, distractors..., needle, distractors..., query]
    and the target is the needle token.

    Args:
        batch_size: Number of sequences to generate.
        seq_len: Total input sequence length.
        vocab_size: Size of the token vocabulary.
        seed: Optional RNG seed for reproducibility.

    Returns:
        input_tokens: [B, seq_len] — the input context.
        target: [B] — the needle token.
    """
    if seq_len < 4:
        raise ValueError("seq_len must be at least 4 for needle task")

    rng = torch.Generator()
    if seed is not None:
        rng.manual_seed(seed)

    data_vocab = vocab_size - SPECIAL_TOKEN_OFFSET
    if data_vocab < 2:
        raise ValueError("vocab_size must allow at least 2 data tokens")

    # For each batch element, pick a query token and a needle token (distinct)
    query_tokens = torch.randint(
        SPECIAL_TOKEN_OFFSET,
        SPECIAL_TOKEN_OFFSET + data_vocab,
        (batch_size,),
        generator=rng,
    )
    needle_tokens = torch.randint(
        SPECIAL_TOKEN_OFFSET,
        SPECIAL_TOKEN_OFFSET + data_vocab,
        (batch_size,),
        generator=rng,
    )
    # Ensure needle != query
    collisions = needle_tokens == query_tokens
    needle_tokens[collisions] = (
        (needle_tokens[collisions] - SPECIAL_TOKEN_OFFSET + 1) % data_vocab
        + SPECIAL_TOKEN_OFFSET
    )

    # Generate distractor tokens (avoiding query and needle per sample)
    # For simplicity, distractors are random from data vocab; slight collision
    # with query/needle is acceptable as the structure makes it unambiguous.
    distractors = torch.randint(
        SPECIAL_TOKEN_OFFSET,
        SPECIAL_TOKEN_OFFSET + data_vocab,
        (batch_size, seq_len),
        generator=rng,
    )

    # Place needle at a random position between 1 and seq_len-2
    # Position 0 = query, position seq_len-1 = query (repeat)
    needle_positions = torch.randint(
        1, seq_len - 1, (batch_size,), generator=rng
    )

    # Build sequences
    input_tokens = distractors.clone()
    input_tokens[:, 0] = query_tokens  # First position is query
    input_tokens[:, -1] = query_tokens  # Last position repeats query

    # Place needle at random position
    for i in range(batch_size):
        input_tokens[i, needle_positions[i]] = needle_tokens[i]

    target = needle_tokens  # [B]

    return input_tokens, target


def generate_associative_recall_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    num_pairs: int = 4,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate associative recall task.

    Format: [key1, val1, key2, val2, ..., separator, query_key]
    The target is the value associated with the queried key.

    Keys and values are drawn from non-overlapping ranges to avoid ambiguity.

    Args:
        batch_size: Number of sequences to generate.
        seq_len: Total input sequence length.
        vocab_size: Size of the token vocabulary.
        num_pairs: Number of key-value pairs to memorize.
        seed: Optional RNG seed for reproducibility.

    Returns:
        input_tokens: [B, seq_len] — the input context.
        target: [B] — the value token for the queried key.
    """
    # Minimum length: 2*num_pairs (pairs) + 1 (separator) + 1 (query) = 2*num_pairs + 2
    min_len = 2 * num_pairs + 2
    if seq_len < min_len:
        raise ValueError(
            f"seq_len must be at least {min_len} for {num_pairs} pairs"
        )

    rng = torch.Generator()
    if seed is not None:
        rng.manual_seed(seed)

    data_vocab = vocab_size - SPECIAL_TOKEN_OFFSET
    if data_vocab < 2 * num_pairs:
        raise ValueError(
            f"vocab_size must allow at least {2 * num_pairs} distinct data tokens"
        )

    # Split data vocab: first half for keys, second half for values
    key_range = data_vocab // 2
    val_range = data_vocab - key_range

    # Generate unique keys per batch element
    # Use randperm-style selection for uniqueness
    keys = torch.zeros(batch_size, num_pairs, dtype=torch.long)
    values = torch.zeros(batch_size, num_pairs, dtype=torch.long)

    for i in range(batch_size):
        perm_k = torch.randperm(key_range, generator=rng)[:num_pairs]
        keys[i] = perm_k + SPECIAL_TOKEN_OFFSET

        perm_v = torch.randperm(val_range, generator=rng)[:num_pairs]
        values[i] = perm_v + SPECIAL_TOKEN_OFFSET + key_range

    # Interleave keys and values: [k1, v1, k2, v2, ...]
    pairs = torch.stack([keys, values], dim=2).reshape(
        batch_size, 2 * num_pairs
    )  # [B, 2*num_pairs]

    # Add separator and query key
    separator = torch.full((batch_size, 1), SEPARATOR_TOKEN, dtype=torch.long)

    # Select a random key to query
    query_indices = torch.randint(0, num_pairs, (batch_size,), generator=rng)
    query_keys = keys[torch.arange(batch_size), query_indices].unsqueeze(
        1
    )  # [B, 1]

    # Target is the value associated with the queried key
    target = values[torch.arange(batch_size), query_indices]  # [B]

    # Build input: [pairs..., separator, query_key]
    input_tokens = torch.cat([pairs, separator, query_keys], dim=1)  # [B, 2*num_pairs + 2]

    # Pad to seq_len if needed (pad with zeros on the left side of pairs)
    current_len = input_tokens.shape[1]
    if current_len < seq_len:
        # Pad between pairs and separator with distractor tokens
        pad_len = seq_len - current_len
        padding = torch.randint(
            SPECIAL_TOKEN_OFFSET,
            SPECIAL_TOKEN_OFFSET + data_vocab,
            (batch_size, pad_len),
            generator=rng,
        )
        # Insert padding after pairs, before separator+query
        input_tokens = torch.cat(
            [pairs, padding, separator, query_keys], dim=1
        )
    elif current_len > seq_len:
        raise ValueError(
            f"seq_len ({seq_len}) too short for {num_pairs} pairs "
            f"(need at least {current_len})"
        )

    return input_tokens, target


@torch.no_grad()
def evaluate_benchmark(
    model: nn.Module,
    generator_fn,
    num_batches: int = 10,
    batch_size: int = 32,
    seq_len: int = 64,
    vocab_size: int = 256,
    seed: int = 42,
    device: torch.device | str = "cpu",
    **generator_kwargs,
) -> dict[str, float]:
    """Evaluate model accuracy on a synthetic benchmark.

    Runs the model on multiple generated batches and reports accuracy
    (fraction of correctly predicted target tokens).

    Args:
        model: The MCR-Attention model (or any model with same interface).
        generator_fn: One of the generate_*_batch functions.
        num_batches: Number of batches to evaluate.
        batch_size: Batch size for each evaluation batch.
        seq_len: Sequence length for generated data.
        vocab_size: Vocabulary size for generated data.
        seed: Base seed (incremented per batch for variety).
        device: Device to run evaluation on.
        **generator_kwargs: Extra kwargs passed to the generator (e.g. num_pairs).

    Returns:
        Dictionary with keys:
            - "accuracy": fraction of correct predictions (0.0 to 1.0)
            - "num_samples": total number of evaluated samples
            - "num_correct": total number of correct predictions
    """
    model.eval()
    total_correct = 0
    total_samples = 0

    for batch_idx in range(num_batches):
        batch_seed = seed + batch_idx
        input_tokens, target = generator_fn(
            batch_size=batch_size,
            seq_len=seq_len,
            vocab_size=vocab_size,
            seed=batch_seed,
            **generator_kwargs,
        )

        input_tokens = input_tokens.to(device)
        target = target.to(device)

        # Model forward: V3 returns [B, N, vocab] (multi-position); take the
        # last position's prediction. V2 legacy returns [B, vocab].
        logits = model(input_tokens)
        if logits.dim() == 3:
            logits = logits[:, -1, :]
        predictions = logits.argmax(dim=-1)  # [B]

        correct = (predictions == target).sum().item()
        total_correct += correct
        total_samples += batch_size

    accuracy = total_correct / total_samples if total_samples > 0 else 0.0

    return {
        "accuracy": accuracy,
        "num_samples": total_samples,
        "num_correct": total_correct,
    }
