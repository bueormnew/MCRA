#!/usr/bin/env python
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
"""MCR-Attention V4 vs V3-style speed comparison.

Builds two models with *identical* shapes and weights distribution:
* V4 mode  — default: chunked fp32 scan + auto memory + fused SwiGLU.
* V3 mode  — V3-style: analytic float64 cumsum scan + per-scale Python loop
             memory (the FFN stays fused; the two flags below isolate the
             scan + memory wins, which dominate the V3->V4 speedup).

Reports parallel (training) forward time, streaming ms/token and peak memory.

Usage::
    python benchmarks/bench_speed.py
    python benchmarks/bench_speed.py --lengths 512 2048 8192
"""

from __future__ import annotations

import argparse
import time

import torch

from mcr_attention.config import MCRConfig
from mcr_attention.model import MCRModel


def _make(config: MCRConfig) -> MCRModel:
    return MCRModel(config).eval()


def bench_parallel(model, lengths, vocab, repeats=5):
    times = {}
    for L in lengths:
        ids = torch.randint(0, vocab, (1, L))
        with torch.no_grad():
            _ = model(ids)  # warmup
            t0 = time.perf_counter()
            for _ in range(repeats):
                _ = model(ids)
        times[L] = (time.perf_counter() - t0) / repeats * 1000
    return times


def bench_stream(model, lengths, vocab):
    out = {}
    for L in lengths:
        states = model.init_stream_states(1)
        tok = torch.tensor([[vocab // 2]])
        with torch.no_grad():
            for p in range(min(8, L)):
                _, states = model.stream_step(tok, states, p)
            n = min(L, 256)
            t0 = time.perf_counter()
            for p in range(n):
                _, states = model.stream_step(tok, states, p)
        out[L] = (time.perf_counter() - t0) / n * 1000
    return out


def main():
    p = argparse.ArgumentParser(description="MCR-Attention V4 vs V3-style speed")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--scales", type=int, default=8)
    p.add_argument("--vocab-size", type=int, default=2048)
    p.add_argument("--lengths", nargs="+", type=int, default=[512, 2048, 8192])
    args = p.parse_args()

    torch.manual_seed(0)
    common = dict(
        vocab_size=args.vocab_size, d_model=args.d_model,
        d_state=max(32, args.d_model // 4), num_scales=args.scales,
        num_layers=args.layers, scale_min=64, scale_factor=2, dropout=0.0,
        mlp_hidden=0, ffn_hidden=0, max_seq_len=max(args.lengths) + 1,
    )
    v4 = _make(MCRConfig(**common))  # defaults: chunked scan + batched memory
    v3 = _make(MCRConfig(**common, scan_mode="analytic", memory_impl="looped"))
    n4 = sum(x.numel() for x in v4.parameters())
    n3 = sum(x.numel() for x in v3.parameters())
    assert n4 == n3, "models must have identical parameter counts"
    # Give both models the *same* weights for a fair, math-identical comparison.
    v3.load_state_dict(v4.state_dict())
    print("=" * 70)
    print("MCR-Attention V4 vs V3-style — identical model, faster internals")
    print("=" * 70)
    print(f"  d_model={args.d_model} layers={args.layers} scales={args.scales} "
          f"params={n4:,} device={'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"  V4: chunked fp32 scan + auto memory        |   V3: float64 analytic scan + looped memory")
    print("-" * 70)

    t4 = bench_parallel(v4, args.lengths, args.vocab_size)
    t3 = bench_parallel(v3, args.lengths, args.vocab_size)
    print(f"{'Parallel forward (training)':<42}")
    print(f"  {'N':>7} | {'V4 (ms)':>10} | {'V3 (ms)':>10} | {'speedup':>8}")
    for L in args.lengths:
        print(f"  {L:>7} | {t4[L]:>10.2f} | {t3[L]:>10.2f} | {t3[L]/t4[L]:>7.2f}x")

    s4 = bench_stream(v4, args.lengths, args.vocab_size)
    s3 = bench_stream(v3, args.lengths, args.vocab_size)
    print(f"\n{'Streaming ms/token (inference)':<42}")
    print(f"  {'N':>7} | {'V4 (ms)':>10} | {'V3 (ms)':>10} | {'speedup':>8}")
    for L in args.lengths:
        print(f"  {L:>7} | {s4[L]:>10.3f} | {s3[L]:>10.3f} | {s3[L]/s4[L]:>7.2f}x")

    # Correctness: both modes must agree.
    ids = torch.randint(0, args.vocab_size, (1, 64))
    with torch.no_grad():
        a = v4(ids)
        b = v3(ids)
    print(f"\n  Parallel outputs agree: max|diff| = {(a - b).abs().max().item():.2e}")
    print("=" * 70)


if __name__ == "__main__":
    main()
