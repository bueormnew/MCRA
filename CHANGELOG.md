# Changelog

All notable changes to **MCR-Attention** are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [3.0.0] — 2026-08-09

A major rewrite that keeps MCRA's mission — **linear cost everywhere (O(N)
training, O(1) per-token streaming), autoregressive, GPT-style but optimized** —
while fixing the consistency, depth, and efficiency gaps of V2.

### Added
- **Stacked blocks (depth).** The model is now `Embedding → [MCRBlock × N] →
  Norm → Head`. Each block is a pre-norm residual of *multi-scale memory +
  attention router* and a *SwiGLU/GELU feed-forward*. Depth without breaking
  linear cost: streaming stays O(1) per token (`config.num_layers`).
- **Per-block feed-forward network** (`SwiGLU` default, `GELU` optional) — the
  only non-linearity in V2 was the head; V3 adds capacity per block while
  keeping O(N)/O(1).
- **Geometric decay initialization.** Each scale's decay is initialized so its
  effective memory horizon is ~`L_k = scale_min · scale_factor^(k-1)` tokens,
  making the model genuinely multi-scale from step 0.
- **O(N) scan.** A new analytic scan (`fast_linear_scan`) computes the linear
  recurrence with a single fused `cumsum` (float64 for stability), with an
  automatic fallback to the stable doubling scan only for pathological ranges.
- **Real HuggingFace integration.** `MCRPretrainedConfig` (PretrainedConfig)
  and `MCRForCausalLM` (PreTrainedModel) with `AutoModelForCausalLM`/
  `AutoConfig` registration, plus a `generate_text` helper and the lightweight
  `MCRAttentionForHF` wrapper for Spaces.
- **V2 compatibility system.** `load_model` auto-detects the architecture from
  the saved config and instantiates the legacy V2 class (bit-exact behavior) or
  V3. `convert_v2_to_v3` migrates old checkpoints to V3 (warm start).
- **Mission benchmark suite** (`benchmarks/run_benchmark.py`) that verifies the
  four pillars: linear training cost, O(1) streaming latency, O(1) streaming
  memory, and train/inference identity.
- **Trainer upgrades:** causal multi-position cross-entropy (a training signal
  at every position), cosine LR decay, optional mixed precision (AMP),
  gradient accumulation, label smoothing, and selective weight decay
  (biases/norms/embeddings/`lambda_param` excluded).
- New tests: train/inference consistency regression, `forward_causal`, blocks,
  V2/V3 compatibility, fast-scan correctness & scaling.

### Changed
- **Train/inference semantics unified (the core fix).** V2 had three different
  memory semantics (windowed offline, causal, streaming) that diverged for
  long-memory scales. V3 computes **exactly the same mathematics** in the
  parallel (training) forward and the streaming (inference) step. Verified:
  cosine ≈ 1.0 between the two.
- `MCRConfig` is the canonical config name (`MCRAttentionConfig` kept as alias);
  `MCRModel` is the canonical model (`MCRAttention`/`MCRAttentionModel` kept).
- `model(input_ids)` now returns `[B, N, vocab]` (causal LM, every position);
  use `predict_next(...)` for `[B, vocab]`.
- License changed to **GNU AGPL-3.0-or-later** (open source with a network-use
  clause). `Development Status` raised to *Production/Stable*.

### Removed
- The windowed offline forward (V2 `forward`) is no longer the training path;
  its behavior is preserved verbatim in `mcr_attention.legacy`.

---

## [2.0.5] — 2026 (legacy)
- HuggingFace integration, lazy imports, single-pass windowed model. Licensed
  under the BUEORM non-commercial license. See `mcr_attention.legacy`.

## [1.x] — 2025 (legacy)
- Initial linear-recurrence + 1×K attention router prototype.
