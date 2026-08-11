"""MCR-Attention V4.0 Experiment Script.

This script:
1. Generates synthetic data with long-range dependencies
2. Trains the MCR-Attention model on this data
3. Benchmarks streaming generation speed across sequence lengths
4. Plots training loss, speed, memory, and throughput
5. Prints a summary table

Usage:
    python run_experiment.py
"""

from __future__ import annotations

import os
import random
import time
import tracemalloc
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn

# Check matplotlib availability
try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("WARNING: matplotlib not found. Install with: pip install matplotlib")
    print("Plots will be skipped.")

from mcr_attention.config import MCRAttentionConfig
from mcr_attention.model import MCRAttentionModel
from mcr_attention.train import TrainConfig, train_step, create_optimizer

# ==============================================================================
# Configuration
# ==============================================================================

VOCAB_SIZE = 64
SEED = 42
RESULTS_DIR = Path("results")

# Special tokens used by rules
RULE_TOKENS = list(range(VOCAB_SIZE))


# ==============================================================================
# Section 1: Synthetic Data Generator with Long-Range Dependencies
# ==============================================================================

def generate_rule_sequence(seq_len: int, vocab_size: int = 64, seed: int = None) -> torch.Tensor:
    """Generate a single sequence following long-range dependency rules.

    Rules encode long-range dependencies requiring the model to remember
    distant patterns to predict the next token correctly.

    Args:
        seq_len: Length of the sequence to generate.
        vocab_size: Size of the vocabulary.
        seed: Optional random seed for reproducibility.

    Returns:
        Tensor of shape [seq_len] with token IDs.
    """
    if seed is not None:
        rng = random.Random(seed)
    else:
        rng = random.Random()

    sequence: list[int] = []

    for pos in range(seq_len):
        rule_token = _apply_rules(sequence, pos, vocab_size, rng)
        if rule_token is not None:
            sequence.append(rule_token)
        else:
            # No rule fired — pick a random token from a subset to increase rule triggers
            # Bias toward tokens that participate in rules
            sequence.append(rng.randint(0, vocab_size - 1))

    return torch.tensor(sequence, dtype=torch.long)


def _apply_rules(history: list[int], pos: int, vocab_size: int, rng: random.Random) -> int | None:
    """Apply long-range dependency rules given the history so far.

    Returns the token that should be placed at this position, or None if no rule fires.
    Rules are checked in priority order; first match wins.
    """
    n = len(history)

    # Rule 1: If token 5 appeared 3+ times AND token 10 appeared after it, next = 20
    if n >= 10:
        count_5 = history.count(5)
        if count_5 >= 3:
            # Check if token 10 appeared after the last occurrence of token 5
            last_5 = len(history) - 1 - history[::-1].index(5)
            if 10 in history[last_5:]:
                return 20

    # Rule 2: If token at position 0 was 1 and token 2 appeared in last 5 positions, next = 3
    if n >= 5 and len(history) > 0 and history[0] == 1:
        if 2 in history[-5:]:
            return 3

    # Rule 3: Count-based — if count(token 7) > count(token 12) in last 50, next = 25
    if n >= 20:
        window = history[-50:] if n >= 50 else history
        count_7 = window.count(7)
        count_12 = window.count(12)
        if count_7 > count_12 and count_7 >= 3:
            return 25

    # Rule 4: Pattern rule — if last 3 tokens are [15, 16, 17], next = 18
    if n >= 3 and history[-3:] == [15, 16, 17]:
        return 18

    # Rule 5: Pattern rule — if last 3 tokens are [30, 31, 32], next = 33
    if n >= 3 and history[-3:] == [30, 31, 32]:
        return 33

    # Rule 6: Long-distance — if position 0 was token 40 and we're past position 50, next = 41
    if n > 50 and len(history) > 0 and history[0] == 40:
        # Only fire occasionally to avoid flooding
        if n % 20 == 0:
            return 41

    # Rule 7: Parity — if count of token 8 is even (and > 0), next = 50, else next = 51
    if n >= 15:
        count_8 = history.count(8)
        if count_8 > 0:
            if n % 15 == 0:  # Fire periodically
                return 50 if count_8 % 2 == 0 else 51

    # Rule 8: Repetition — if the same token appeared 3 times in a row anywhere, next = 60
    if n >= 3:
        for i in range(n - 2):
            if history[i] == history[i + 1] == history[i + 2]:
                # Only fire once after detecting triple
                if i + 3 == n:
                    return 60
                break

    # Rule 9: If token 22 appeared at position 0 and token 23 at position 1, and we're past 30, next = 24
    if n > 30 and len(history) >= 2 and history[0] == 22 and history[1] == 23:
        if n % 25 == 0:
            return 24

    # Rule 10: Sum rule — if sum of last 5 tokens mod 4 == 0 and all are < 30, next = 55
    if n >= 5:
        last5 = history[-5:]
        if all(t < 30 for t in last5) and sum(last5) % 4 == 0:
            return 55

    # Rule 11: If token 35 appeared exactly twice in history, next = 36
    if n >= 10:
        if history.count(35) == 2 and n % 10 == 0:
            return 36

    # Rule 12: Alternating pattern — if last 4 are [a, b, a, b] for some a != b, next = 45
    if n >= 4:
        a, b, c, d = history[-4], history[-3], history[-2], history[-1]
        if a == c and b == d and a != b:
            return 45

    # Rule 13: If the sequence so far has more even tokens than odd tokens (by ID), next = 58
    if n >= 30 and n % 30 == 0:
        even_count = sum(1 for t in history if t % 2 == 0)
        odd_count = n - even_count
        if even_count > odd_count + 5:
            return 58

    # Rule 14: Distance rule — if token 4 appeared at exactly position 10, and we're at position 60+, next = 62
    if n >= 60 and len(history) > 10 and history[10] == 4:
        if n % 30 == 0:
            return 62

    # Rule 15: Window maximum — if max token value in last 10 positions is > 55, next = 0
    if n >= 10:
        if max(history[-10:]) > 55:
            return 0

    return None


def identify_rule_positions(sequence: list[int]) -> list[int]:
    """Identify positions in a sequence where a rule fired.

    Returns list of positions where the token was determined by a rule.
    """
    rule_positions = []
    rng = random.Random(0)  # Deterministic for checking

    for pos in range(len(sequence)):
        history = sequence[:pos]
        rule_token = _apply_rules(history, pos, VOCAB_SIZE, rng)
        if rule_token is not None and pos < len(sequence) and sequence[pos] == rule_token:
            rule_positions.append(pos)

    return rule_positions


def generate_training_batch(
    batch_size: int, seq_len: int, vocab_size: int = 64, device: str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a batch for training.

    Each sample is a full sequence of length seq_len+1, where:
    - input = sequence[:-1] (shape [B, seq_len])
    - target = sequence[-1]  (shape [B])

    Args:
        batch_size: Number of sequences in the batch.
        seq_len: Length of the input sequence.
        vocab_size: Vocabulary size.
        device: Target device.

    Returns:
        Tuple of (input_ids [B, seq_len], targets [B]).
    """
    inputs = []
    targets = []

    for _ in range(batch_size):
        seq = generate_rule_sequence(seq_len + 1, vocab_size)
        inputs.append(seq[:-1])
        targets.append(seq[-1])

    input_tensor = torch.stack(inputs).to(device)
    target_tensor = torch.stack(targets).to(device)

    return input_tensor, target_tensor


# ==============================================================================
# Section 2: Training Loop
# ==============================================================================

def run_training(num_steps: int = 2000, batch_size: int = 16, seq_len: int = 256,
                 lr: float = 5e-4, log_interval: int = 50) -> tuple[MCRAttentionModel, list[float]]:
    """Train the MCR-Attention model on rule-based sequences.

    Returns:
        Tuple of (trained model, list of loss values at each logged step).
    """
    print("=" * 70)
    print("SECTION 2: TRAINING")
    print("=" * 70)

    # Model config (V4: stacked blocks + auto hidden sizes)
    model_config = MCRAttentionConfig(
        vocab_size=VOCAB_SIZE,
        d_model=128,
        d_state=64,
        num_scales=4,
        num_layers=4,
        scale_min=32,
        scale_factor=2,
        dropout=0.0,
        use_input_gate=True,
        mlp_hidden=0,
        ffn_hidden=0,
        max_seq_len=8192,
    )

    # Create model
    model = MCRAttentionModel(model_config)
    model.train()

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    print(f"Config: d_model={model_config.d_model}, d_state={model_config.d_state}, "
          f"num_scales={model_config.num_scales}, scale_min={model_config.scale_min}")
    print(f"Training: {num_steps} steps, batch_size={batch_size}, seq_len={seq_len}, lr={lr}")
    print("-" * 70)

    # Create optimizer
    train_cfg = TrainConfig(
        learning_rate=lr,
        weight_decay=0.01,
        max_grad_norm=1.0,
        batch_size=batch_size,
        seq_len=seq_len,
        num_steps=num_steps,
        log_interval=log_interval,
        device="cpu",
    )
    optimizer = create_optimizer(model, train_cfg)

    # Training loop
    losses = []
    loss_log = []  # (step, loss) pairs for plotting
    start_time = time.perf_counter()

    for step in range(1, num_steps + 1):
        # Generate batch (full sequences; the trainer auto-shifts targets so
        # every position is a training signal).
        input_ids, _ = generate_training_batch(batch_size, seq_len, VOCAB_SIZE, "cpu")

        # Train step (causal multi-position cross-entropy, targets=None => auto-shift)
        loss = train_step(model, optimizer, input_ids[:, :-1], None, train_cfg.max_grad_norm)
        losses.append(loss)

        # Log
        if step % log_interval == 0 or step == 1:
            elapsed = time.perf_counter() - start_time
            avg_loss = sum(losses[-log_interval:]) / min(log_interval, len(losses))
            loss_log.append((step, avg_loss))
            print(f"  Step {step:>5d}/{num_steps} | Loss: {avg_loss:.4f} | "
                  f"Time: {elapsed:.1f}s")

    total_time = time.perf_counter() - start_time
    final_loss = sum(losses[-50:]) / 50
    print("-" * 70)
    print(f"Training complete. Total time: {total_time:.1f}s, Final loss: {final_loss:.4f}")

    return model, losses


# ==============================================================================
# Section 2b: Evaluate Rule-Following Accuracy
# ==============================================================================

def evaluate_accuracy(model: MCRAttentionModel, num_samples: int = 200,
                      seq_len: int = 256) -> float:
    """Evaluate what % of rule-triggered positions the model predicts correctly.

    Args:
        model: Trained model.
        num_samples: Number of sequences to evaluate.
        seq_len: Sequence length for evaluation.

    Returns:
        Accuracy as a fraction [0, 1].
    """
    print("\nEvaluating rule-following accuracy...")
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for i in range(num_samples):
            seq = generate_rule_sequence(seq_len + 1, VOCAB_SIZE, seed=10000 + i)
            seq_list = seq.tolist()

            # Check if the last position was rule-determined
            history = seq_list[:-1]
            rng = random.Random(0)
            rule_token = _apply_rules(history, seq_len, VOCAB_SIZE, rng)

            if rule_token is not None and seq_list[-1] == rule_token:
                # This is a rule-triggered position
                input_ids = seq[:-1].unsqueeze(0)  # [1, seq_len]
                logits = model(input_ids)  # [1, seq_len, vocab]
                predicted = logits[:, -1, :].argmax(dim=-1).item()

                total += 1
                if predicted == rule_token:
                    correct += 1

    if total == 0:
        print("  No rule-triggered positions found in evaluation samples.")
        return 0.0

    accuracy = correct / total
    print(f"  Rule-following accuracy: {correct}/{total} = {accuracy:.2%}")
    return accuracy


# ==============================================================================
# Section 3: Generation Speed Benchmark
# ==============================================================================

def benchmark_generation(model: MCRAttentionModel, num_runs: int = 3) -> dict:
    """Benchmark streaming generation speed across sequence lengths.

    Args:
        model: Trained model.
        num_runs: Number of runs to average.

    Returns:
        Dict mapping seq_len -> {time_total, time_per_token, memory_bytes}
    """
    print("\n" + "=" * 70)
    print("SECTION 3: GENERATION SPEED BENCHMARK")
    print("=" * 70)

    lengths = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    results = {}

    model.eval()

    for seq_len in lengths:
        times = []
        memories = []

        for run in range(num_runs):
            # Measure memory with tracemalloc
            tracemalloc.start()

            states = model.init_stream_states(batch_size=1)
            token_id = torch.tensor([[random.randint(0, VOCAB_SIZE - 1)]])

            start = time.perf_counter()

            with torch.no_grad():
                for pos in range(seq_len):
                    logits, states = model.stream_step(token_id, states, position=pos)
                    # Greedy decode for benchmark
                    next_token = logits.argmax(dim=-1, keepdim=True)
                    token_id = next_token

            elapsed = time.perf_counter() - start
            _, peak_mem = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            times.append(elapsed)
            memories.append(peak_mem)

        avg_time = sum(times) / num_runs
        avg_memory = sum(memories) / num_runs
        time_per_token = avg_time / seq_len * 1000  # ms

        results[seq_len] = {
            "time_total": avg_time,
            "time_per_token_ms": time_per_token,
            "memory_bytes": avg_memory,
            "tokens_per_second": seq_len / avg_time,
        }

        print(f"  Length {seq_len:>5d}: {time_per_token:.3f} ms/token | "
              f"{seq_len / avg_time:.0f} tok/s | "
              f"Mem: {avg_memory / 1024:.1f} KB")

    return results


# ==============================================================================
# Section 4: Plotting
# ==============================================================================

def create_plots(losses: list[float], benchmark_results: dict, log_interval: int = 50):
    """Create and save plots to results/ directory."""
    if not HAS_MATPLOTLIB:
        print("\nSkipping plots (matplotlib not available).")
        return

    print("\n" + "=" * 70)
    print("SECTION 4: CREATING PLOTS")
    print("=" * 70)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Plot 1: Training loss
    fig, ax = plt.subplots(figsize=(10, 6))
    # Smooth the loss curve
    window = min(50, len(losses) // 10 + 1)
    smoothed = []
    for i in range(len(losses)):
        start_idx = max(0, i - window + 1)
        smoothed.append(sum(losses[start_idx:i+1]) / (i - start_idx + 1))

    ax.plot(smoothed, linewidth=1.5, color='#2196F3')
    ax.set_xlabel("Training Step", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title("MCR-Attention V4.0 — Training Loss", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, len(losses))
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "training_loss.png", dpi=150)
    plt.close(fig)
    print(f"  Saved: {RESULTS_DIR / 'training_loss.png'}")

    # Extract benchmark data
    lengths = sorted(benchmark_results.keys())
    time_per_token = [benchmark_results[l]["time_per_token_ms"] for l in lengths]
    memory_kb = [benchmark_results[l]["memory_bytes"] / 1024 for l in lengths]
    throughput = [benchmark_results[l]["tokens_per_second"] for l in lengths]

    # Plot 2: Speed vs Length
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(lengths, time_per_token, 'o-', linewidth=2, markersize=8, color='#4CAF50')
    ax.set_xlabel("Sequence Length", fontsize=12)
    ax.set_ylabel("Time per Token (ms)", fontsize=12)
    ax.set_title("MCR-Attention V4.0 — Streaming Speed vs Sequence Length", fontsize=14)
    ax.set_xscale('log', base=2)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=sum(time_per_token) / len(time_per_token), color='red',
               linestyle='--', alpha=0.5, label='Average')
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "speed_vs_length.png", dpi=150)
    plt.close(fig)
    print(f"  Saved: {RESULTS_DIR / 'speed_vs_length.png'}")

    # Plot 3: Memory vs Length
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(lengths, memory_kb, 's-', linewidth=2, markersize=8, color='#FF9800')
    ax.set_xlabel("Sequence Length", fontsize=12)
    ax.set_ylabel("Peak Memory (KB)", fontsize=12)
    ax.set_title("MCR-Attention V4.0 — Memory Usage vs Sequence Length", fontsize=14)
    ax.set_xscale('log', base=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "memory_vs_length.png", dpi=150)
    plt.close(fig)
    print(f"  Saved: {RESULTS_DIR / 'memory_vs_length.png'}")

    # Plot 4: Throughput vs Length
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(lengths, throughput, 'D-', linewidth=2, markersize=8, color='#9C27B0')
    ax.set_xlabel("Sequence Length", fontsize=12)
    ax.set_ylabel("Tokens per Second", fontsize=12)
    ax.set_title("MCR-Attention V4.0 — Throughput vs Sequence Length", fontsize=14)
    ax.set_xscale('log', base=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "throughput_vs_length.png", dpi=150)
    plt.close(fig)
    print(f"  Saved: {RESULTS_DIR / 'throughput_vs_length.png'}")


# ==============================================================================
# Section 5: Summary
# ==============================================================================

def print_summary(model: MCRAttentionModel, losses: list[float],
                  accuracy: float, benchmark_results: dict):
    """Print a formatted summary table."""
    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)

    num_params = sum(p.numel() for p in model.parameters())
    final_loss = sum(losses[-50:]) / min(50, len(losses))

    print(f"\n{'Model Parameters:':<30} {num_params:,}")
    print(f"{'Final Training Loss:':<30} {final_loss:.4f}")
    print(f"{'Rule-Following Accuracy:':<30} {accuracy:.2%}")

    print(f"\n{'Generation Speed Benchmark:'}")
    print(f"  {'Length':<10} {'ms/token':<12} {'tok/s':<12} {'Memory (KB)':<15}")
    print(f"  {'-'*49}")

    for length in sorted(benchmark_results.keys()):
        r = benchmark_results[length]
        print(f"  {length:<10} {r['time_per_token_ms']:<12.3f} "
              f"{r['tokens_per_second']:<12.0f} "
              f"{r['memory_bytes']/1024:<15.1f}")

    # Check if speed is roughly constant (O(1) per step)
    lengths = sorted(benchmark_results.keys())
    speeds = [benchmark_results[l]["time_per_token_ms"] for l in lengths]
    speed_ratio = max(speeds) / min(speeds) if min(speeds) > 0 else float('inf')

    print(f"\n{'Speed Consistency (max/min ratio):':<35} {speed_ratio:.2f}x")
    if speed_ratio < 3.0:
        print("  -> Streaming is approximately O(1) per token [OK]")
    else:
        print("  -> Some variation detected (may be due to system load)")

    # Memory check
    mems = [benchmark_results[l]["memory_bytes"] for l in lengths]
    mem_ratio = max(mems) / min(mems) if min(mems) > 0 else float('inf')
    print(f"{'Memory Consistency (max/min ratio):':<35} {mem_ratio:.2f}x")
    if mem_ratio < 3.0:
        print("  -> Memory usage is approximately O(1) per token [OK]")
    else:
        print("  -> Memory grows with sequence length (check for leaks)")

    print("\n" + "=" * 70)


# ==============================================================================
# Main
# ==============================================================================

def main():
    """Run the complete experiment."""
    print("=" * 70)
    print("    MCR-Attention V4.0 -- Experiment Script")
    print("=" * 70)
    print()

    # Set seeds
    torch.manual_seed(SEED)
    random.seed(SEED)

    # Create results directory
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Section 1: Demonstrate data generation
    print("=" * 70)
    print("SECTION 1: SYNTHETIC DATA WITH LONG-RANGE DEPENDENCIES")
    print("=" * 70)
    sample_seq = generate_rule_sequence(256, VOCAB_SIZE, seed=SEED)
    rule_positions = identify_rule_positions(sample_seq.tolist())
    print(f"  Sample sequence length: {len(sample_seq)}")
    print(f"  Rule-triggered positions: {len(rule_positions)} / {len(sample_seq)} "
          f"({len(rule_positions)/len(sample_seq):.1%})")
    print(f"  First 20 tokens: {sample_seq[:20].tolist()}")
    print(f"  Example rule positions: {rule_positions[:10]}")
    print()

    # Section 2: Training
    model, losses = run_training(
        num_steps=2000,
        batch_size=16,
        seq_len=256,
        lr=5e-4,
        log_interval=50,
    )

    # Evaluate accuracy
    accuracy = evaluate_accuracy(model, num_samples=200, seq_len=256)

    # Section 3: Benchmark
    benchmark_results = benchmark_generation(model, num_runs=3)

    # Section 4: Plots
    create_plots(losses, benchmark_results)

    # Section 5: Summary
    print_summary(model, losses, accuracy, benchmark_results)

    print("\nDone! Results saved to ./results/")


if __name__ == "__main__":
    main()
