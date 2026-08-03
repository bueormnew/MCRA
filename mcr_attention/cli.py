# SPDX-License-Identifier: BUEORM-MCR-CRL-1.0
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# BUEORM MCR-Attention Community & Research License v1.0 - Non-commercial use only.
# Contact: dalusx64@gmail.com | GitHub: bueormnew
"""Command-line interface for MCR-Attention.

Provides commands for inspecting saved models, running benchmarks,
and generating tokens from trained models.

Usage:
    mcr-attention info <path>
    mcr-attention benchmark [--lengths ...] [--vocab-size N] [--d-model N]
    mcr-attention generate <path> --prompt 1 2 3 [--max-tokens N] [--temperature T]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def cmd_info(args: argparse.Namespace) -> None:
    """Show model info from a saved model directory."""
    path = Path(args.path)
    config_path = path / "config.json"

    if not config_path.exists():
        print(f"Error: No config.json found at {path}", file=sys.stderr)
        sys.exit(1)

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    print(f"MCR-Attention Model: {path}")
    print("=" * 50)
    print(f"  Version:        2.0.0")
    print(f"  vocab_size:     {config.get('vocab_size', 'N/A')}")
    print(f"  d_model:        {config.get('d_model', 'N/A')}")
    print(f"  d_state:        {config.get('d_state', 'N/A')}")
    print(f"  num_scales:     {config.get('num_scales', 'N/A')}")
    print(f"  scale_min:      {config.get('scale_min', 'N/A')}")
    print(f"  scale_factor:   {config.get('scale_factor', 'N/A')}")
    print(f"  max_seq_len:    {config.get('max_seq_len', 'N/A')}")
    print(f"  mlp_hidden:     {config.get('mlp_hidden', 'N/A')}")
    print(f"  tie_embeddings: {config.get('tie_embeddings', 'N/A')}")
    print(f"  dropout:        {config.get('dropout', 'N/A')}")

    # Check for metadata
    metadata_path = path / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        print()
        print("Metadata:")
        for k, v in metadata.items():
            print(f"  {k}: {v}")

    # Check model weights file size
    weights_path = path / "model.pt"
    if weights_path.exists():
        size_mb = weights_path.stat().st_size / (1024 * 1024)
        print()
        print(f"  Weights file:   {size_mb:.2f} MB")

    # Estimate parameter count
    if "vocab_size" in config and "d_model" in config:
        import torch
        from mcr_attention.config import MCRAttentionConfig
        from mcr_attention.model import MCRAttentionModel

        cfg = MCRAttentionConfig(**config)
        model = MCRAttentionModel(cfg)
        num_params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters:     {num_params:,}")


def cmd_benchmark(args: argparse.Namespace) -> None:
    """Run speed benchmark across different sequence lengths."""
    import torch
    from mcr_attention.config import MCRAttentionConfig
    from mcr_attention.model import MCRAttentionModel

    config = MCRAttentionConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        d_state=args.d_model // 4,
        num_scales=4,
        scale_min=16,
        scale_factor=2,
        dropout=0.0,
        mlp_hidden=args.d_model * 4,
        max_seq_len=max(args.lengths) + 1,
    )

    model = MCRAttentionModel(config)
    model.eval()

    num_params = sum(p.numel() for p in model.parameters())
    print(f"MCR-Attention Benchmark")
    print(f"  d_model={args.d_model}, vocab_size={args.vocab_size}")
    print(f"  Parameters: {num_params:,}")
    print("=" * 60)
    print(f"{'Length':>8} | {'Time (ms)':>10} | {'Tokens/sec':>12} | {'Memory (MB)':>12}")
    print("-" * 60)

    for length in args.lengths:
        token_ids = torch.randint(0, args.vocab_size, (1, length))

        # Warmup
        with torch.no_grad():
            _ = model(token_ids)

        # Timed run
        num_runs = 10
        start = time.perf_counter()
        with torch.no_grad():
            for _ in range(num_runs):
                _ = model(token_ids)
        elapsed = (time.perf_counter() - start) / num_runs * 1000  # ms

        tokens_per_sec = length / (elapsed / 1000)

        # Rough memory estimate
        mem_mb = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0

        print(f"{length:>8} | {elapsed:>10.2f} | {tokens_per_sec:>12.0f} | {mem_mb:>12.2f}")

    print("-" * 60)
    print("Done.")


def cmd_generate(args: argparse.Namespace) -> None:
    """Generate tokens from a saved model."""
    from mcr_attention.api import load_model, generate, GenerationConfig

    model = load_model(args.path, device="auto")

    config = GenerationConfig(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )

    print(f"Prompt tokens: {args.prompt}")
    print(f"Generating {args.max_tokens} tokens (temp={args.temperature})...")
    print()

    tokens = generate(model, prompt=args.prompt, config=config)

    print(f"Generated tokens: {tokens}")
    print(f"Total length: {len(args.prompt) + len(tokens)}")


def main() -> None:
    """Main entry point for the MCR-Attention CLI."""
    parser = argparse.ArgumentParser(
        prog="mcr-attention",
        description="MCR-Attention V2.0 — Multi-Scale Compressed Recurrent Attention",
    )
    subparsers = parser.add_subparsers(dest="command")

    # mcr-attention info
    info_parser = subparsers.add_parser("info", help="Show model info")
    info_parser.add_argument("path", help="Path to saved model directory")

    # mcr-attention benchmark
    bench_parser = subparsers.add_parser("benchmark", help="Run speed benchmark")
    bench_parser.add_argument(
        "--lengths",
        nargs="+",
        type=int,
        default=[32, 128, 512, 2048, 8192],
        help="Sequence lengths to benchmark",
    )
    bench_parser.add_argument(
        "--vocab-size", type=int, default=64, help="Vocabulary size"
    )
    bench_parser.add_argument(
        "--d-model", type=int, default=128, help="Model dimension"
    )

    # mcr-attention generate
    gen_parser = subparsers.add_parser("generate", help="Generate from model")
    gen_parser.add_argument("path", help="Path to saved model directory")
    gen_parser.add_argument(
        "--prompt", nargs="+", type=int, required=True, help="Prompt token IDs"
    )
    gen_parser.add_argument(
        "--max-tokens", type=int, default=100, help="Max tokens to generate"
    )
    gen_parser.add_argument(
        "--temperature", type=float, default=1.0, help="Sampling temperature"
    )
    gen_parser.add_argument(
        "--top-k", type=int, default=0, help="Top-k filtering (0=disabled)"
    )
    gen_parser.add_argument(
        "--top-p", type=float, default=1.0, help="Top-p nucleus sampling (1.0=disabled)"
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    if args.command == "info":
        cmd_info(args)
    elif args.command == "benchmark":
        cmd_benchmark(args)
    elif args.command == "generate":
        cmd_generate(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
