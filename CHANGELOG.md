# Changelog

All notable changes to **MCR-Attention** are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [4.1.0] — 2026-08-11

V4.1 adds speed and tooling on top of 4.0 (no math changes).

### Added
- **Optional Triton scan kernel** (`mcr_attention/triton_scan.py`): fused GPU
  implementation of the hierarchical chunked scan — one program per
  (row, chunk) for the local scan (shifted-prefix closed form, fp32) and a
  second kernel for the start-state correction. Auto-selected on CUDA when
  Triton is installed (`pip install mcr-attention[triton]`); the caller falls
  back to the torch scan when Triton is missing or the per-chunk decay range
  would overflow the fp32 form. Chunk size and block sizes come from
  `scan_chunk_size`/`d_state` — no hardcoded sizes.
- **RoPE cos/sin cache** (`embedding.py`): tables are cached and grown
  geometrically on demand; streaming generation is a lookup, not a per-token
  trig computation. Unbounded (supports the unbounded-context guarantee).
- **HuggingFace test suite** (`tests/test_hf.py`): `AutoModelForCausalLM`
  roundtrip (remote code), `AutoConfig` roundtrip, streaming cache semantics,
  HF-vs-native greedy generation equality. Model sizes are pytest
  parameters. CI now installs `.[dev,hf]` so these run on every PR.
- `MCRConfig.scan_mode="triton"` to force the kernel (with a fallback
  warning), `scan_mode="chunked"` auto-prefers it on CUDA.

### Changed
- `embedding.rope.inv_freq` is now a **persistent buffer** (saved in
  checkpoints) so HF's meta-device loading (`low_cpu_mem_usage`) restores it
  exactly; `load_model` injects it for older V3/V4 checkpoints that lack it.
- `MCRConfig.arch_version` default → `"4.1.0"`.

### Fixed
- `MCRForCausalLM.generate_text` used `self.tokenizer` directly; now
  `getattr(self, "tokenizer", None)` (an `nn.Module` raises `AttributeError`
  for unset attributes instead of returning `None`).
- HF `from_pretrained` (meta device) produced garbage RoPE frequencies for
  non-persistent `inv_freq` — fixed by making it persistent.

### Tests
- 138 passed, 5 skipped (Triton-on-CUDA tests skip without a GPU): added
  `tests/test_hf.py` (10 cases, 2 sizes each) and `tests/test_triton_scan.py`
  (module contract + CUDA correctness vs the torch reference).



V4 keeps the V3 architecture and its math (multi-scale linear recurrences +
1×K attention router, train == inference, unbounded soft windows) and makes it
faster, unbounded in context, and fully tooled. **V3 checkpoints load
automatically with identical math** (pure weight reshape); V2 checkpoints keep
loading bit-exact.

### Added
- **Unbounded context.** `MCRModel.forward_chunked(token_ids, chunk_size)`
  processes sequences of any length with bounded peak memory, carrying the
  recurrent states chunk-to-chunk. It computes the same recurrence as
  `forward` on the whole sequence. Streaming generation was already O(1) per
  token; RoPE offsets are unbounded.
- **Hierarchical chunked scan** (`scan.py`): O(N) fp32 scan built from
  per-chunk local scans (shifted-prefix closed form with an automatic robust
  fallback) + a tiny carry scan over chunks. Supports an explicit
  `initial_state`/`final_state`, making long-context chunking exact. ~2x
  faster than the V3 float64 `cumsum` on CPU, and avoids the crippled float64
  rate on GPU (the dominant training-time win for the notebooks).
- **Batched multi-scale memory** (`memory.py`): all K scales share stacked
  `[K, ...]` weight tensors; projections run as one einsum and the scan runs
  once over `[K·B, N, d_state]` instead of K separate scans. New config
  `memory_impl="auto"` (batched on CUDA, per-scale loop on CPU).
- **Fused SwiGLU** (`feedforward.py`): gate + up projections merged into a
  single `[2h, d]` linear (halves the FFN GEMM count; math identical).
- **Real HF streaming.** `MCRForCausalLM` now exposes the recurrent states as
  a transformers `MCRCache`, so `model.generate(...)` streams O(1) per token
  instead of re-running the parallel forward every step. Inherits
  `GenerationMixin` (required by transformers ≥ 4.50).
- **Speed-comparison benchmark** (`benchmarks/bench_speed.py`): V4 default
  vs V3-style internals on identical weights.
- **Real training example** (`examples/train_spanish_mini.py`): end-to-end
  char-level LM training on Spanish public-domain text (Cervantes) — loss
  drops far below chance and the model generates text; runs on CPU in minutes.

### Changed
- `MCRModel` state dict layout: memory parameters are now stacked per scale
  (`blocks.{i}.memory.{lambda_param,B_weight,gate_weight,gate_bias,out_weight}`
  with a `[K, ...]` leading axis) and the SwiGLU is `ffn.w_gu` + `ffn.w_down`.
  `load_model` transparently migrates V3 checkpoints; `convert_v3_to_v4`
  materializes the migration; `convert_v2_to_v4` replaces `convert_v2_to_v3`
  (kept as alias).
- Streaming states are now flat: one `[K, B, d_state]` tensor per layer
  (was: a Python list per scale). `_states_to_device`, `generate`, CLI and
  benchmarks updated accordingly.
- `parallel_scan` returns `(hiddens, final_state)` and honors
  `chunk_size`/`initial_state`; `fast_linear_scan` gained `initial_state`.
- RMSNorm no longer copies to float32 when the input is already fp32.
- `max_seq_len` is informational only (nothing bounds context in V4).
- Version tag: `MCRConfig.arch_version` default `"4.0.0"`.

### Fixed
- **CLI bug:** `mcr-attention benchmark` crashed with
  `AttributeError: 'Namespace' object has no attribute 'num_layers'` — fixed.
- **Silent embedding-tie footgun:** `tie_embeddings=True` with
  `mlp_hidden != d_model` now emits a `UserWarning` instead of silently not
  tying.
- **HF `generate` was quadratic** (re-scored the prompt per token) — now
  streams via the recurrent cache.
- `run_experiment.py` labels said "V2.0" while running the V3/V4 engine —
  updated to V4.

### Tests
- 116 tests (was 104): chunked scan correctness (all chunk sizes, masks,
  initial states, chained chunks, strong-decay robustness, gradients),
  state-carry memory, `forward_chunked` == `forward`, V3 checkpoint
  auto-migration math-identity, V3→V4 conversion, updated streaming state
  layout.

---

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
