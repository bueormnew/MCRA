# MCR-Attention V4.1

**Multi-Scale Compressed Recurrent Attention** — an autoregressive language
model architecture that replaces quadratic self-attention with **K multi-scale
linear recurrences** (unbounded soft windows that compress the whole context
into K memory vectors) and a tiny **1×K attention router**, stacked into
configurable depth.

> **Mission:** keep using attention — but simple and *linear everywhere*.
> **O(N) training**, **O(1) per-token streaming inference**, **unbounded
> context**, GPT-style autoregressive generation, optimized.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/license-AGPL--3.0--or--later-red.svg)](./LICENSE)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](./tests)

---

## Why MCR-Attention?

Transformers scale quadratically with sequence length. MCR-Attention keeps the
*idea* of attention (a learned query attending over context) but operates over
**K compressed recurrent memory vectors** instead of all N tokens. Each memory
scale is an independent linear recurrence with a learned decay, so:

| Mode | Time | Memory |
|------|------|--------|
| **Training** (parallel scan) | **O(N)** | O(N · layers · K · d_state) |
| **Chunked long-context** (`forward_chunked`) | **O(N)** | O(chunk · layers · K · d_state) |
| **Streaming inference** | **O(1) per token** | O(layers · K · d_state) |

Measured on the bundled benchmark suite (CPU, d_model=128, 2 layers):

```
[1] Parallel training cost: time ratio 27.3x over 32x length   -> ~LINEAR  PASS
[2] Streaming latency: 1.24 -> 1.37 ms/token                   -> FLAT     PASS (O(1))
[3] Streaming memory: 1.0 KB constant                          -> FLAT     PASS (O(1))
[4] Train/inference identity: cosine 1.00000000                -> IDENTICAL PASS
```

## What's new (V4.1 vs V4.0, then V4.0 vs V3)

V4 keeps V3's philosophy and math — and makes it *much* faster, unbounded in
context, and fully tooled:

- **Faster scan.** The O(N) recurrence now runs on a hierarchical **chunked
  scan in float32** (was: float64 `cumsum`). Same O(N) complexity, no
  overflow regimes, and on GPU it avoids the crippled float64 rate — the
  single biggest per-step win for the training notebooks.
- **Batched multi-scale memory.** All K scales live in one module with
  stacked `[K, ...]` weights: **one** einsum projection and **one** scan for
  all scales instead of K Python loops (`memory_impl="auto"` picks batched on
  CUDA, looped on CPU).
- **Fused SwiGLU.** Gate+up projections merged into a single `[2h, d]` linear
  (half the GEMMs of V3's FFN).
- **Unbounded context.** The model never resets: `MCRModel.forward_chunked`
  consumes sequences of *any* length (100k, 1M tokens…) with bounded peak
  memory, computing exactly the same recurrence as a full-sequence pass.
  Streaming already was O(1) per token; RoPE positions are unbounded.
- **Real streaming in HuggingFace.** `MCRForCausalLM.generate(...)` now uses a
  genuine recurrent cache (`MCRCache`), so `model.generate()` is O(1) per
  token instead of re-scoring the prompt every step.
- **Compatibility.** V3 checkpoints load automatically (pure weight
  reshape — identical math); V2 checkpoints keep loading bit-exact, and
  `convert_v2_to_v4` / `convert_v3_to_v4` migrate directories.
- **Fixes & polish.** CLI `benchmark` crash fixed, silent embedding-tie
  warning, 116 tests, new speed-comparison benchmark
  (`benchmarks/bench_speed.py`) and a real end-to-end training example in
  Spanish (`examples/train_spanish_mini.py`).

See [CHANGELOG.md](./CHANGELOG.md) for the full diff.

### V4.1 — Triton scan, HF tests, RoPE cache

- **Optional Triton scan kernel** (`mcr_attention/triton_scan.py`): a fused
  GPU implementation of the chunked scan (two kernels: local scan +
  start-state correction). Auto-selected on CUDA when
  `pip install mcr-attention[triton]` is present; falls back to the torch
  scan otherwise. Chunk size and block sizes are parameters
  (`scan_chunk_size`, `d_state`) — nothing hardcoded.
- **RoPE cache**: cos/sin tables are cached and grown geometrically, so
  streaming generation is a table lookup instead of per-token trig.
- **HuggingFace test suite** (`tests/test_hf.py`, run in CI):
  AutoModelForCausalLM roundtrip, real streaming via `MCRCache`,
  config roundtrips. Model sizes are parametrized, not hardcoded.
- `MCRConfig.arch_version` → `4.1.0`.

---

## Installation

```bash
pip install mcr-attention
```

Optional extras:

```bash
pip install "mcr-attention[dev]"        # pytest, hypothesis
pip install "mcr-attention[hf]"         # transformers + huggingface-hub
pip install "mcr-attention[triton]"      # optional Triton scan kernel (GPU)
pip install "mcr-attention[benchmark]"  # matplotlib
pip install "mcr-attention[all]"
```

From source:

```bash
git clone https://github.com/bueormnew/MCRA.git
cd MCRA
pip install -e ".[dev]"
```

---

## Quick start

### Create a model

```python
from mcr_attention import MCRConfig, create_model

config = MCRConfig(vocab_size=50257, d_model=512, num_layers=6)
model = create_model(config)
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")
```

### Train (causal multi-position LM)

```python
import torch
from mcr_attention import Trainer
from mcr_attention.api import TrainingConfig

model = create_model(vocab_size=50257, d_model=512, num_layers=6)

def data_fn():
    # Return a batch of token sequences [B, N]; the trainer auto-shifts targets
    # (predicts token t+1 from position t) so every position is a training signal.
    return torch.randint(0, 50257, (16, 512))

trainer = Trainer(model, TrainingConfig(
    num_steps=10000, learning_rate=3e-4, warmup_steps=500,
    lr_schedule="cosine", use_amp=True, save_dir="ckpt/", save_interval=1000,
    compile=True,  # torch.compile (best on GPU)
))
stats = trainer.fit(data_fn)
print(f"Final loss: {stats['final_loss']:.4f}")
```

> You may also return `(input_ids, targets)` — `targets` can be `[B, N]`
> (multi-position) or `[B]` (single last-token, V2-compatible).

### Save / load

```python
from mcr_attention import save_model, load_model

save_model(model, "my_model/")            # config.json + model.pt + metadata.json
model = load_model("my_model/", device="auto")  # auto-detects V2 vs V3/V4
```

### Generate (O(1) per token streaming)

```python
from mcr_attention import generate, GenerationConfig

tokens = generate(model, prompt=[1, 2, 3], config=GenerationConfig(
    max_tokens=200, temperature=0.8, top_k=50, top_p=0.9,
    repetition_penalty=1.1, seed=42,
))
# Greedy: temperature=0.0
```

### Unbounded context (long documents)

```python
logits = model.forward_chunked(long_input_ids, chunk_size=2048)
# Same recurrence as model(long_input_ids), but peak memory is bounded by
# one chunk — works for any length. Streaming generation is already O(1)/token.
```

---

## Architecture

```
Token IDs
   │
   ▼
[Embedding + RoPE]                 ── position-aware token representations
   │
   ▼
┌─────────────── repeated num_layers times (pre-norm residuals) ───────────┐
│                                                                          │
│   m = RMSNorm(x)                                                         │
│   C = MultiScaleMemory(m)        ── K linear recurrences (unbounded):    │
│   │        h_t = a_k · h_{t-1} + B_k · m_t   (parallel scan / 1 step)    │
│   │        C ∈ R^{K × d}  (one compressed memory per scale)              │
│   ▼                                                                      │
│   z = AttentionRouter(C, m)      ── 1 query × K keys softmax attention   │
│   x = x + Dropout(z)              (residual)                             │
│   │                                                                      │
│   ▼                                                                      │
│   x = x + Dropout(FFN(RMSNorm(x)))  ── fused SwiGLU / GELU MLP           │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
   │
   ▼
RMSNorm → LanguageHead → logits [B, N, vocab]
```

**Training** runs the parallel scan over the whole sequence and produces logits
at every position. **Streaming** runs one recurrence step per token. The two
are mathematically identical at each position — there is no train/inference
gap.

### Multi-scale memory — the original idea, without fixed windows

The original MCR idea is preserved: **linear windows that compress information
linearly, then attention over the compressed vectors**. In V4 (as in V3) the
"windows" are *soft*: each scale `k` has a learned decay
`a_k = exp(-softplus(λ_k))` and is initialized so its effective horizon is
roughly `L_k = scale_min · scale_factor^(k-1)` tokens (short scales forget
fast, long scales retain). Because the recurrence is linear and unbounded,
every scale compresses **the entire context** into its state vector — no
fixed-size window, so context length is unlimited (info beyond a scale's
horizon simply decays away, which is fine: they are compressions).

### Attention router

A **1-query × K-key** attention: the query is formed from the current token and
the longest-scale memory; keys/values are the K memory vectors. It is O(K)
(cheap) regardless of sequence length.

---

## Configuration

```python
MCRConfig(
    vocab_size=50257,     # token vocabulary
    d_model=512,          # residual-stream width (must be even for RoPE)
    d_state=128,          # recurrent state width per scale
    num_scales=8,         # number of memory scales (K)
    num_layers=6,         # depth (stacked blocks)
    scale_min=256,        # nominal shortest horizon
    scale_factor=2,       # geometric ratio between horizons
    rope_base=10000.0,    # RoPE base frequency
    dropout=0.1,
    use_input_gate=True,  # learned sigmoid input gate per scale
    use_rope=True,
    init_scales_geometric=True,
    ffn_type="swiglu",    # "swiglu" or "gelu"
    ffn_hidden=0,         # 0 = auto (8/3 · d_model)
    tie_embeddings=False,
    mlp_hidden=0,         # head MLP width (0 = auto: 4 · d_model)
    max_seq_len=32768,    # informational only — context is unbounded in V4
    scan_mode="chunked",  # "chunked" (V4; auto-uses Triton on CUDA) | "triton" | "analytic" | "sequential"
    scan_chunk_size=64,   # positions per chunk in the hierarchical scan
    memory_impl="auto",   # "auto" (batched on CUDA, looped on CPU) | "batched" | "looped"
)
```

---

## Fine-tuning

```python
from mcr_attention import load_model
from mcr_attention.finetune import finetune, FinetuneConfig

model = load_model("my_model/")
stats = finetune(model, data_fn, FinetuneConfig(
    learning_rate=1e-4, num_steps=500, freeze_embeddings=True, freeze_memory=True,
))
```

Selective freezing: `freeze_embeddings`, `freeze_memory`, `freeze_router`,
`freeze_ffn`, or `freeze_all_except(model, ["head"])`.

---

## HuggingFace integration

Real `transformers` integration (requires `mcr-attention[hf]`):

```python
from mcr_attention.hf import MCRForCausalLM, MCRPretrainedConfig, push_to_hub, from_pretrained

# AutoModel-compatible
model = MCRForCausalLM(MCRPretrainedConfig(vocab_size=50257, num_layers=6, d_model=512))

# Hub
push_to_hub(model, "username/my-mcr", tokenizer=tokenizer)
model = from_pretrained("username/my-mcr")
print(model.generate_text("Once upon a time", max_new_tokens=200))
```

`MCRForCausalLM` supports the standard HF `model.generate(...)` with a real
recurrent cache (`MCRCache`) — generation streams token by token, O(1) per
token, and works with `AutoModelForCausalLM.from_pretrained`.

---

## Compatibility: V2 and V3 models

| Checkpoint | On `load_model` |
|---|---|
| V2 (no `arch_version`) | loads the **legacy V2 class**, bit-exact behavior |
| V3 (`arch_version` 3.x) | loads into the **V4 model** — automatic weight migration, identical math |
| V4 | loads natively |

```python
from mcr_attention import load_model, convert_v2_to_v4, convert_v3_to_v4

old = load_model("v2_model/")                  # legacy V2, identical behavior
convert_v2_to_v4("v2_model/", "v4_model/", num_layers=1)  # warm-start migration
convert_v3_to_v4("v3_model/", "v4_model/")     # pure reshape, math-identical
```

---

## CLI

```bash
mcr-attention info path/to/model/                       # show model info
mcr-attention benchmark --lengths 256 1024 4096 --layers 2   # speed/memory
mcr-attention generate path/to/model/ --prompt 1 2 3 --max-tokens 50 --temperature 0.8
```

---

## Benchmarks

Run the mission-verification suite:

```bash
python benchmarks/run_benchmark.py --d-model 128 --layers 2
```

It checks the four pillars and reports PASS/FAIL:
1. **Linear training cost** — parallel forward time grows ~linearly with N.
2. **O(1) streaming** — per-token latency is flat as N grows.
3. **O(1) streaming memory** — peak memory is flat.
4. **Train/inference identity** — parallel logits == streaming logits.

Compare V4 vs V3-style internals on identical weights:

```bash
python benchmarks/bench_speed.py --d-model 256 --layers 4 --scales 8
```

Synthetic-quality tasks (copy / needle / associative recall) live in
`mcr_attention.benchmarks`.

HuggingFace integration tests run in CI (`pip install -e ".[dev,hf]"`) and
cover `AutoModelForCausalLM`/`AutoConfig` roundtrips and streaming generation
via the recurrent cache.

---

## Examples & development

```bash
# Real end-to-end training in Spanish (runs on CPU in ~2-5 min):
python examples/train_spanish_mini.py --steps 600

pip install -e ".[dev]"
pytest tests/ -v                 # 116 tests, all green
python benchmarks/run_benchmark.py
```

## License

**GNU AGPL-3.0-or-later**. See [LICENSE](./LICENSE).

- **Author:** Gerson Fabian Buenahora Ormaza (BUEORM)
- **GitHub:** [bueormnew/MCRA](https://github.com/bueormnew/MCRA)
- **Contact:** dalusx64@gmail.com

MCR-Attention is free software: you can redistribute it and/or modify it under
the terms of the GNU Affero General Public License as published by the Free
Software Foundation, either version 3 of the License, or (at your option) any
later version. Network use (e.g. offering the model as a service) triggers the
source-disclosure obligation — see section 13 of the AGPL.
