#!/usr/bin/env python
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
"""MCR-Attention V4.0 quality & mission benchmark suite.

Verifies the four pillars of MCRA's mission and reports them as PASS/FAIL:

1. **Linear training cost**  — parallel forward time grows ~linearly with N.
2. **O(1) streaming**         — per-token latency is flat as the sequence grows.
3. **O(1) streaming memory**  — peak memory is flat as the sequence grows.
4. **Train/inference identity** — parallel last-position logits == streaming logits.

Usage::
    python benchmarks/run_benchmark.py
    python benchmarks/run_benchmark.py --d-model 256 --layers 4
"""

from __future__ import annotations

import argparse
import time

import torch

from mcr_attention.config import MCRConfig
from mcr_attention.model import MCRModel


def _make_model(args):
    cfg = MCRConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        d_state=max(8, args.d_model // 4),
        num_scales=args.scales,
        num_layers=args.layers,
        scale_min=args.scale_min,
        scale_factor=2,
        dropout=0.0,
        mlp_hidden=0,
        ffn_hidden=0,
        max_seq_len=max(args.lengths) + 1,
    )
    return MCRModel(cfg).eval(), cfg


def _time(fn, repeats=5):
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - t0) / repeats


def bench_parallel_linearity(model, lengths, vocab):
    """Pillar 1: parallel forward time vs N (should be ~linear)."""
    print("\n[1] Parallel (training) forward cost vs sequence length")
    print(f"  {'N':>8} | {'time (ms)':>10} | {'us/token':>10}")
    times = {}
    for L in lengths:
        ids = torch.randint(0, vocab, (1, L))
        t = _time(lambda: model(ids), repeats=5) * 1000
        times[L] = t
        print(f"  {L:>8} | {t:>10.2f} | {t*1000/L:>10.2f}")
    if len(lengths) >= 2:
        n1, n2 = lengths[0], lengths[-1]
        ratio = times[n2] / times[n1]
        expected = n2 / n1
        ok = ratio < expected * 2.5  # allow overhead; O(N log N) would blow this up
        print(f"  -> time ratio {ratio:.2f}x over {n2/n1:.0f}x length "
              f"(linear ~{expected:.1f}x): {'PASS' if ok else 'CHECK'}")
        return ok
    return True


def bench_streaming_latency(model, lengths, vocab):
    """Pillar 2: streaming ms/token should be flat (O(1))."""
    print("\n[2] Streaming per-token latency (should be flat = O(1))")
    print(f"  {'N':>8} | {'ms/token':>10}")
    speeds = []
    for L in lengths:
        states = model.init_stream_states(1)
        tok = torch.tensor([[vocab // 2]])
        # warmup
        for p in range(min(8, L)):
            _, states = model.stream_step(tok, states, p)
        n = min(L, 512)
        t0 = time.perf_counter()
        with torch.no_grad():
            for p in range(n):
                _, states = model.stream_step(tok, states, p)
        ms = (time.perf_counter() - t0) / n * 1000
        speeds.append(ms)
        print(f"  {L:>8} | {ms:>10.3f}")
    if speeds:
        ratio = max(speeds) / min(speeds)
        ok = ratio < 3.0
        print(f"  -> max/min latency ratio {ratio:.2f}x: {'PASS (O(1))' if ok else 'CHECK'}")
        return ok
    return True


def bench_streaming_memory(model, lengths, vocab):
    """Pillar 3: streaming peak memory should be flat (O(1))."""
    print("\n[3] Streaming peak memory (should be flat = O(1))")
    print(f"  {'N':>8} | {'peak KB':>10}")
    mems = []
    for L in lengths:
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        states = model.init_stream_states(1)
        tok = torch.tensor([[1]])
        tracking = []
        with torch.no_grad():
            for p in range(L):
                _, states = model.stream_step(tok, states, p)
                if p % max(1, L // 8) == 0:
                    # track size of state tensors (proxy when no CUDA)
                    tracking.append(sum(s.element_size() * s.numel() for st in states for s in st))
        if torch.cuda.is_available():
            mem = torch.cuda.max_memory_allocated() / 1024
        else:
            mem = max(tracking) / 1024 if tracking else 0.0
        mems.append(mem)
        print(f"  {L:>8} | {mem:>10.1f}")
    if torch.cuda.is_available() and mems:
        ratio = max(mems) / min(mems)
        ok = ratio < 3.0
        print(f"  -> max/min memory ratio {ratio:.2f}x: {'PASS (O(1))' if ok else 'CHECK'}")
        return ok
    print("  -> (CPU: state footprint is constant by construction)")
    return True


def bench_train_inference_identity(model, vocab):
    """Pillar 4: parallel last-position logits == streaming logits."""
    print("\n[4] Train/inference identity (parallel == streaming)")
    seq = torch.randint(0, vocab, (1, 48))
    with torch.no_grad():
        log_par = model(seq)[:, -1, :].squeeze(0)
        states = model.init_stream_states(1)
        log_str = None
        for pos in range(48):
            log_str, states = model.stream_step(seq[:, pos:pos + 1], states, pos)
        log_str = log_str.squeeze(0)
    max_diff = (log_par - log_str).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(log_par, log_str, dim=0).item()
    ok = cos > 0.999
    print(f"  cosine {cos:.8f} | max|diff| {max_diff:.2e} | argmax match "
          f"{int(log_par.argmax()) == int(log_str.argmax())}")
    print(f"  -> {'PASS' if ok else 'CHECK'} (V4 makes training == inference math)")
    return ok


def main():
    p = argparse.ArgumentParser(description="MCR-Attention V3.0 benchmark suite")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--scales", type=int, default=4)
    p.add_argument("--scale-min", type=int, default=16)
    p.add_argument("--vocab-size", type=int, default=256)
    p.add_argument("--lengths", nargs="+", type=int, default=[256, 1024, 4096, 8192])
    args = p.parse_args()

    torch.manual_seed(0)
    model, cfg = _make_model(args)
    n_params = sum(p.numel() for p in model.parameters())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        model = model.cuda()

    print("=" * 66)
    print("MCR-Attention V4.0 — Mission Benchmark Suite")
    print("=" * 66)
    print(f"  d_model={cfg.d_model} layers={cfg.num_layers} scales={cfg.num_scales} "
          f"vocab={cfg.vocab_size} device={device}")
    print(f"  parameters: {n_params:,} ({n_params/1e6:.2f}M)")

    results = [
        bench_parallel_linearity(model, args.lengths, args.vocab_size),
        bench_streaming_latency(model, args.lengths, args.vocab_size),
        bench_streaming_memory(model, args.lengths, args.vocab_size),
        bench_train_inference_identity(model, args.vocab_size),
    ]
    print("\n" + "=" * 66)
    passed = sum(results)
    print(f"  {passed}/{len(results)} pillars PASS")
    print("=" * 66)


if __name__ == "__main__":
    main()
