# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Command-line interface for MCR-Attention V3.0.

Usage::
    mcr-attention info <path>
    mcr-attention benchmark [--lengths ...] [--vocab-size N] [--d-model N] [--layers N]
    mcr-attention generate <path> --prompt 1 2 3 [--max-tokens N] [--temperature T]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from mcr_attention import __version__


def cmd_info(args: argparse.Namespace) -> None:
    """Show model info from a saved model directory."""
    path = Path(args.path)
    config_path = path / "config.json"
    if not config_path.exists():
        print(f"Error: No config.json found at {path}", file=sys.stderr)
        sys.exit(1)
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    arch = config.get("arch_version", "2.0 (inferred)")
    print(f"MCR-Attention Model: {path}")
    print("=" * 50)
    print(f"  Version:        {__version__} (saved arch: {arch})")
    for key in ("vocab_size", "d_model", "d_state", "num_scales", "num_layers",
                "scale_min", "scale_factor", "max_seq_len", "mlp_hidden",
                "ffn_type", "ffn_hidden", "tie_embeddings", "use_rope", "dropout"):
        if key in config:
            print(f"  {key:<15}: {config[key]}")

    metadata_path = path / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        print("\nMetadata:")
        for k, v in metadata.items():
            print(f"  {k}: {v}")

    weights_path = path / "model.pt"
    if weights_path.exists():
        size_mb = weights_path.stat().st_size / (1024 * 1024)
        print(f"\n  Weights file: {size_mb:.2f} MB")

    if "vocab_size" in config and "d_model" in config:
        from mcr_attention.api import load_model

        model = load_model(str(path))
        num_params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters:    {num_params:,}")


def cmd_benchmark(args: argparse.Namespace) -> None:
    """Run speed benchmark across different sequence lengths."""
    import torch
    from mcr_attention.config import MCRConfig
    from mcr_attention.model import MCRModel

    config = MCRConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        d_state=max(8, args.d_model // 4),
        num_scales=4,
        num_layers=args.layers,
        scale_min=16,
        scale_factor=2,
        dropout=0.0,
        mlp_hidden=0,
        ffn_hidden=0,
        max_seq_len=max(args.lengths) + 1,
    )
    model = MCRModel(config).eval()
    num_params = sum(p.numel() for p in model.parameters())

    print("MCR-Attention V3.0 Benchmark")
    print(f"  d_model={args.d_model}, vocab_size={args.vocab_size}, layers={args.num_layers}")
    print(f"  Parameters: {num_params:,}")
    print("=" * 64)
    print(f"{'Length':>8} | {'Parallel (ms)':>13} | {'Tok/s (parallel)':>17} | {'Stream ms/tok':>14}")
    print("-" * 64)

    for length in args.lengths:
        token_ids = torch.randint(0, args.vocab_size, (1, length))
        with torch.no_grad():
            _ = model(token_ids)  # warmup
            for _ in range(2):
                _ = model(token_ids)
        num_runs = 5
        start = time.perf_counter()
        with torch.no_grad():
            for _ in range(num_runs):
                _ = model(token_ids)
        par_ms = (time.perf_counter() - start) / num_runs * 1000
        tok_s = length / (par_ms / 1000)

        # streaming ms/token
        states = model.init_stream_states(1)
        tok = torch.tensor([[1]])
        for p in range(min(8, length)):
            _, states = model.stream_step(tok, states, p)
        n_stream = min(length, 256)
        start = time.perf_counter()
        with torch.no_grad():
            for p in range(n_stream):
                _, states = model.stream_step(tok, states, p)
        stream_ms = (time.perf_counter() - start) / n_stream * 1000

        print(f"{length:>8} | {par_ms:>13.2f} | {tok_s:>17.0f} | {stream_ms:>14.3f}")
    print("-" * 64)
    print("Done.")


def cmd_generate(args: argparse.Namespace) -> None:
    """Generate tokens from a saved model."""
    from mcr_attention.api import load_model, generate, GenerationConfig

    model = load_model(args.path, device="auto")
    config = GenerationConfig(
        max_tokens=args.max_tokens, temperature=args.temperature,
        top_k=args.top_k, top_p=args.top_p,
    )
    print(f"Prompt tokens: {args.prompt}")
    print(f"Generating {args.max_tokens} tokens (temp={args.temperature})...\n")
    tokens = generate(model, prompt=args.prompt, config=config)
    print(f"Generated tokens: {tokens}")
    print(f"Total length: {len(args.prompt) + len(tokens)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mcr-attention",
        description=f"MCR-Attention V{__version__} — Multi-Scale Compressed Recurrent Attention",
    )
    subparsers = parser.add_subparsers(dest="command")

    info_parser = subparsers.add_parser("info", help="Show model info")
    info_parser.add_argument("path", help="Path to saved model directory")

    bench_parser = subparsers.add_parser("benchmark", help="Run speed benchmark")
    bench_parser.add_argument("--lengths", nargs="+", type=int, default=[32, 128, 512, 2048, 8192])
    bench_parser.add_argument("--vocab-size", type=int, default=64)
    bench_parser.add_argument("--d-model", type=int, default=128)
    bench_parser.add_argument("--layers", type=int, default=2)

    gen_parser = subparsers.add_parser("generate", help="Generate from model")
    gen_parser.add_argument("path", help="Path to saved model directory")
    gen_parser.add_argument("--prompt", nargs="+", type=int, required=True)
    gen_parser.add_argument("--max-tokens", type=int, default=100)
    gen_parser.add_argument("--temperature", type=float, default=1.0)
    gen_parser.add_argument("--top-k", type=int, default=0)
    gen_parser.add_argument("--top-p", type=float, default=1.0)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(0)
    {"info": cmd_info, "benchmark": cmd_benchmark, "generate": cmd_generate}[args.command](args)


if __name__ == "__main__":
    main()
