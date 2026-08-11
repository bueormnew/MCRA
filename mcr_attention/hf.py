# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""HuggingFace integration for MCR-Attention V4.0.

Provides a *real* transformers integration:

* :class:`MCRPretrainedConfig` — a ``PretrainedConfig`` subclass, so configs
  round-trip through the Hub and ``AutoConfig`` works.
* :class:`MCRForCausalLM` — a ``PreTrainedModel`` wrapping :class:`MCRModel`
  with a causal-LM ``forward`` (loss when ``labels`` given), HF ``generate``
  support, and ``generate_text`` convenience. Registered with
  ``AutoModelForCausalLM``.
* :class:`MCRCache` — the recurrent memory states exposed as a real
  ``transformers`` cache, so ``model.generate(...)`` **streams token by token
  (O(1) per token)** instead of re-running the parallel forward every step.
* :class:`MCRAttentionForHF` — a lightweight convenience wrapper for Spaces.
* :func:`push_to_hub` / :func:`from_pretrained` — Hub upload/download helpers.

Requires: ``pip install mcr-attention[hf]`` (i.e. transformers + huggingface-hub).
This module is imported lazily, so the base install never requires transformers.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch

from mcr_attention.config import MCRConfig
from mcr_attention.model import MCRModel
from mcr_attention.api import GenerationConfig, generate as _generate_tokens, save_model, load_model

try:  # transformers is an optional dependency of this module only.
    from transformers import PretrainedConfig, PreTrainedModel
    from transformers.modeling_outputs import ModelOutput
    from transformers.modeling_utils import ModuleUtilsMixin  # noqa: F401
    try:
        from transformers.generation import GenerationMixin
    except ImportError:  # older transformers: PreTrainedModel already has generate
        GenerationMixin = object  # type: ignore[misc,assignment]
    try:
        from transformers.cache_utils import Cache
        _HAS_CACHE = True
    except ImportError:  # older transformers without cache_utils
        Cache = object  # type: ignore[misc,assignment]
        _HAS_CACHE = False
    _HAS_TRANSFORMERS = True
except Exception:  # pragma: no cover - exercised only without transformers
    PretrainedConfig = object  # type: ignore[misc,assignment]
    PreTrainedModel = object  # type: ignore[misc,assignment]
    GenerationMixin = object  # type: ignore[misc,assignment]
    ModelOutput = dict  # type: ignore[misc,assignment]
    Cache = object  # type: ignore[misc,assignment]
    _HAS_CACHE = False
    _HAS_TRANSFORMERS = False


# --------------------------------------------------------------------------- config


class MCRPretrainedConfig(PretrainedConfig):  # type: ignore[misc]
    """HuggingFace ``PretrainedConfig`` for MCR-Attention V3."""

    model_type = "mcr"

    def __init__(
        self,
        vocab_size: int = 32000,
        d_model: int = 512,
        d_state: int = 128,
        num_scales: int = 8,
        num_layers: int = 6,
        scale_min: int = 256,
        scale_factor: int = 2,
        rope_base: float = 10000.0,
        dropout: float = 0.1,
        use_input_gate: bool = True,
        use_rope: bool = True,
        init_scales_geometric: bool = True,
        ffn_type: str = "swiglu",
        ffn_hidden: int = 0,
        tie_embeddings: bool = False,
        mlp_hidden: int = 0,
        max_seq_len: int = 32768,
        arch_version: str = "4.0.0",
        scan_mode: str = "chunked",
        scan_chunk_size: int = 64,
        memory_impl: str = "auto",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_state = d_state
        self.num_scales = num_scales
        self.num_layers = num_layers
        self.scale_min = scale_min
        self.scale_factor = scale_factor
        self.rope_base = rope_base
        self.dropout = dropout
        self.use_input_gate = use_input_gate
        self.use_rope = use_rope
        self.init_scales_geometric = init_scales_geometric
        self.ffn_type = ffn_type
        self.ffn_hidden = ffn_hidden
        self.tie_embeddings = tie_embeddings
        self.mlp_hidden = mlp_hidden
        self.max_seq_len = max_seq_len
        self.arch_version = arch_version
        self.scan_mode = scan_mode
        self.scan_chunk_size = scan_chunk_size
        self.memory_impl = memory_impl

    @classmethod
    def from_mcr_config(cls, config: MCRConfig) -> "MCRPretrainedConfig":
        return cls(**asdict(config))

    def to_mcr_config(self) -> MCRConfig:
        fields = {f.name: getattr(self, f.name) for f in MCRConfig.__dataclass_fields__.values()}
        return MCRConfig(**fields)


# --------------------------------------------------------------------------- model


if _HAS_TRANSFORMERS:

    class MCRCache(Cache):  # type: ignore[misc]
        """Recurrent memory states exposed as a transformers ``Cache``.

        One ``[K, B, d_state]`` tensor per layer. ``model.generate(...)``
        passes this object back and forth, so every generated token costs
        O(1) work — real streaming, no quadratic re-scoring of the prompt.
        """

        def __init__(self, states=None, length: int = 0, num_layers: int = 0) -> None:
            # transformers >= 4.50 requires `layers` or `layer_class_to_replicate`;
            # this cache manages its own state tensors, so an empty list suffices.
            super().__init__(layers=[])  # type: ignore[arg-type]
            self.states = states if states is not None else [None] * num_layers
            self.length = length

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return self.length

        def get_max_length(self, layer_idx: int | None = None) -> int:
            return 10**9  # unbounded context

        def reorder_cache(self, beam_idx: torch.LongTensor):
            device = self.states[0].device if self.states and self.states[0] is not None else beam_idx.device
            idx = beam_idx.to(device)
            self.states = [
                s.index_select(1, idx) if s is not None else s for s in self.states
            ]
            return self

        def batch_select_indices(self, indices: torch.Tensor):
            idx = indices.to(self.states[0].device)
            self.states = [
                s.index_select(0, idx) if s is not None else s for s in self.states
            ]
            return self

        def crop(self, tokens_to_remove: int) -> None:
            self.length = max(0, self.length - tokens_to_remove)

        def reset(self) -> None:
            self.states = [None] * len(self.states)
            self.length = 0

        def update(self, key_states, value_states, layer_idx: int, *args, **kwargs):
            # The model updates this cache directly; nothing to cache here.
            return key_states, value_states

        def __iter__(self):
            return iter(self.states)

        def __len__(self):
            return len(self.states)

        def __getitem__(self, i):
            return self.states[i]

    class MCRForCausalLM(PreTrainedModel, GenerationMixin):  # type: ignore[misc]
        """HuggingFace ``PreTrainedModel`` causal-LM wrapper around :class:`MCRModel`.

        Works with ``AutoModelForCausalLM.from_pretrained`` and the standard
        ``model.generate(...)`` API. Generation streams token by token using
        :class:`MCRCache` (the recurrent memory states) — O(1) per token.
        """

        config_class = MCRPretrainedConfig
        base_model_prefix = "model"
        _no_split_modules = ["MCRBlock"]
        supports_gradient_checkpointing = False

        def __init__(self, config: MCRPretrainedConfig) -> None:
            super().__init__(config)
            self.config = config
            self.model = MCRModel(config.to_mcr_config())
            self.post_init()

        def forward(
            self,
            input_ids=None,
            labels=None,
            attention_mask=None,
            past_key_values=None,
            use_cache=True,
            **kwargs,
        ):
            """Causal-LM forward with optional recurrent cache.

            * ``past_key_values is None`` -> full parallel (prefill) forward;
              returns logits at every position and (if ``use_cache``) the
              resulting memory states.
            * ``past_key_values`` is an :class:`MCRCache` -> streams the
              (single) new token O(1), returns only its logits.
            """
            if past_key_values is None:
                logits, states = self.model(input_ids, mask=attention_mask, return_states=True)
                loss = None
                if labels is not None:
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = labels[:, 1:].contiguous()
                    loss = torch.nn.functional.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
                    )
                out = {"logits": logits}
                if loss is not None:
                    out["loss"] = loss
                if use_cache:
                    out["past_key_values"] = MCRCache(states, length=input_ids.shape[1])
                return ModelOutput(out)

            # Streaming step(s): only the new token(s) should arrive here.
            cache = past_key_values
            states = cache.states
            past_length = cache.get_seq_length()
            device = input_ids.device
            logits = None
            for j in range(input_ids.shape[1]):
                pos = past_length + j
                logits, states = self.model.stream_step(input_ids[:, j:j + 1], states, pos)
            cache.states = states
            cache.length = past_length + input_ids.shape[1]
            # HF generate expects [B, N, vocab] logits; stream_step returns [B, vocab].
            logits = logits.unsqueeze(1)
            out = {"logits": logits}
            if labels is not None:
                loss = torch.nn.functional.cross_entropy(logits, labels)
                out["loss"] = loss
            if use_cache:
                out["past_key_values"] = cache
            return ModelOutput(out)

        def prepare_inputs_for_generation(self, input_ids, past_key_values=None, **kwargs):
            if past_key_values is not None and past_key_values.get_seq_length() > 0:
                # Generation steps only need the current token.
                input_ids = input_ids[:, -1:]
            return {
                "input_ids": input_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache", True),
            }

        def _reorder_cache(self, past_key_values, beam_idx):
            if hasattr(past_key_values, "reorder_cache"):
                return past_key_values.reorder_cache(beam_idx)
            return past_key_values

        def _prepare_cache_for_generation(self, generation_config, model_kwargs, *args, **kwargs) -> bool:
            """Skip the generic HF cache machinery — MCR uses its own recurrent
            :class:`MCRCache` (the memory states), created lazily on the first
            forward call (prefill)."""
            return False

        @torch.no_grad()
        def generate_text(
            self,
            prompt: str,
            max_new_tokens: int = 200,
            temperature: float = 0.8,
            top_k: int = 50,
            top_p: float = 0.9,
            repetition_penalty: float = 1.1,
            do_sample: bool = True,
        ) -> str:
            if self.tokenizer is None:  # type: ignore[attr-defined]
                raise RuntimeError("No tokenizer attached. Set MCRForCausalLM().tokenizer.")
            ids = self.tokenizer.encode(prompt)
            gen = _generate_tokens(
                self.model,
                prompt=ids,
                config=GenerationConfig(
                    max_tokens=max_new_tokens,
                    temperature=0.0 if not do_sample else temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                ),
            )
            return self.tokenizer.decode(ids + gen, skip_special_tokens=True)

    # Register with Auto* registries (no-op if transformers too old).
    try:
        MCRPretrainedConfig.register_for_auto_class("AutoConfig")
        MCRForCausalLM.register_for_auto_class("AutoModelForCausalLM")
    except Exception:  # pragma: no cover
        pass

else:  # transformers not installed

    class MCRForCausalLM:  # type: ignore[no-redef]
        """Stub raised when transformers is not installed."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "transformers is required for MCRForCausalLM.\n"
                "Install it with: pip install mcr-attention[hf]"
            )


# --------------------------------------------------------------------------- convenience wrapper


class MCRAttentionForHF:
    """Lightweight wrapper for quick inference in Spaces/pipelines.

    For full HF tooling (AutoModel, pipelines, ``Trainer``) use
    :class:`MCRForCausalLM` instead.
    """

    def __init__(self, model: MCRModel, tokenizer=None, config: MCRConfig | None = None):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or model.config
        self._device = next(model.parameters()).device

    @classmethod
    def from_pretrained(cls, repo_id_or_path, tokenizer_name=None, device="auto", revision=None, cache_dir=None):
        if device == "auto":
            device = _auto_device()
        local = Path(repo_id_or_path)
        model_dir = str(local) if (local.exists() and local.is_dir()) else _download_from_hub(
            repo_id_or_path, revision=revision, cache_dir=cache_dir
        )
        model = load_model(model_dir, device=device)
        tokenizer = _load_tokenizer(tokenizer_name) if tokenizer_name else None
        if tokenizer is None:
            tok_info = os.path.join(model_dir, "tokenizer_info.json")
            if os.path.exists(tok_info):
                with open(tok_info) as f:
                    tok_name = json.load(f).get("name")
                if tok_name:
                    tokenizer = _load_tokenizer(tok_name)
        return cls(model, tokenizer=tokenizer, config=model.config)

    @classmethod
    def from_model(cls, model, tokenizer=None):
        return cls(model, tokenizer=tokenizer)

    def generate_text(self, prompt, max_new_tokens=200, temperature=0.8, top_k=50, top_p=0.9,
                      repetition_penalty=1.1, do_sample=True):
        if self.tokenizer is None:
            raise RuntimeError("No tokenizer loaded.")
        ids = self.tokenizer.encode(prompt)
        gen = _generate_tokens(
            self.model, prompt=ids,
            config=GenerationConfig(
                max_tokens=max_new_tokens, temperature=0.0 if not do_sample else temperature,
                top_k=top_k, top_p=top_p, repetition_penalty=repetition_penalty,
            ),
        )
        return self.tokenizer.decode(ids + gen, skip_special_tokens=True)

    def generate(self, input_ids, max_new_tokens=200, temperature=1.0, top_k=50, top_p=0.9,
                 repetition_penalty=1.1, do_sample=True, **kwargs):
        prompt = input_ids[0].tolist() if input_ids.dim() == 2 else input_ids.tolist()
        gen = _generate_tokens(
            self.model, prompt=prompt,
            config=GenerationConfig(
                max_tokens=max_new_tokens, temperature=0.0 if not do_sample else temperature,
                top_k=top_k, top_p=top_p, repetition_penalty=repetition_penalty,
            ),
        )
        return torch.tensor([prompt + gen], dtype=torch.long)

    def save_pretrained(self, save_directory, **kwargs):
        save_model(self.model, save_directory)
        if self.tokenizer is not None:
            tok_name = getattr(self.tokenizer, "name_or_path", None) or "unknown"
            with open(os.path.join(save_directory, "tokenizer_info.json"), "w") as f:
                json.dump({"name": tok_name, "vocab_size": self.config.vocab_size}, f, indent=2)
        print(f"Model saved to {save_directory}")

    def push_to_hub(self, repo_id, commit_message="Upload MCR-Attention model", private=False, token=None, **kwargs):
        return push_to_hub(self.model, repo_id, tokenizer=self.tokenizer,
                           commit_message=commit_message, private=private, token=token)

    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def eval(self):
        self.model.eval(); return self

    def to(self, device):
        self.model = self.model.to(device); self._device = device; return self

    def parameters(self):
        return self.model.parameters()

    @property
    def device(self):
        return self._device

    def __repr__(self):
        n = sum(p.numel() for p in self.model.parameters())
        return (f"MCRAttentionForHF(params={n:,} ({n/1e6:.1f}M), "
                f"layers={self.config.num_layers}, d_model={self.config.d_model}, device={self._device})")


# --------------------------------------------------------------------------- module functions


def push_to_hub(model, repo_id, tokenizer=None, commit_message="Upload MCR-Attention model",
                private=False, token=None, metadata=None) -> str:
    """Push an MCR-Attention model to the HuggingFace Hub."""
    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError:
        raise ImportError(
            "huggingface-hub is required to push to Hub.\n"
            "Install with: pip install mcr-attention[hf]"
        )
    api = HfApi(token=token)
    try:
        create_repo(repo_id, private=private, token=token, exist_ok=True)
    except Exception as e:
        print(f"Warning: Could not create repo: {e}")
    with tempfile.TemporaryDirectory() as tmpdir:
        save_model(model, tmpdir, metadata=metadata)
        if tokenizer is not None:
            tok_name = getattr(tokenizer, "name_or_path", None) or "unknown"
            with open(os.path.join(tmpdir, "tokenizer_info.json"), "w") as f:
                json.dump({"name": tok_name, "vocab_size": model.config.vocab_size}, f, indent=2)
        _write_model_card(tmpdir, model, repo_id, tokenizer)
        api.upload_folder(folder_path=tmpdir, repo_id=repo_id, commit_message=commit_message)
    url = f"https://huggingface.co/{repo_id}"
    print(f"Model uploaded to: {url}")
    return url


def from_pretrained(repo_id_or_path, tokenizer_name=None, device="auto", revision=None, cache_dir=None):
    """Load an MCR-Attention model from the Hub or a local path (wrapper form)."""
    return MCRAttentionForHF.from_pretrained(
        repo_id_or_path, tokenizer_name=tokenizer_name, device=device,
        revision=revision, cache_dir=cache_dir,
    )


# --------------------------------------------------------------------------- internal helpers


def _auto_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_tokenizer(tokenizer_name: str):
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        return tok
    except ImportError:
        raise ImportError("transformers is required to load tokenizers. pip install mcr-attention[hf]")
    except Exception as e:
        print(f"Warning: Could not load tokenizer '{tokenizer_name}': {e}")
        return None


def _download_from_hub(repo_id, revision=None, cache_dir=None) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ImportError("huggingface-hub is required. pip install mcr-attention[hf]")
    print(f"Downloading model from Hub: {repo_id} ...")
    local_dir = snapshot_download(
        repo_id=repo_id, revision=revision, cache_dir=cache_dir,
        ignore_patterns=["*.md", "*.gitattributes"],
    )
    print(f"Downloaded to: {local_dir}")
    return local_dir


def _write_model_card(save_dir, model, repo_id, tokenizer=None):
    config = model.config
    n = sum(p.numel() for p in model.parameters())
    tok_name = getattr(tokenizer, "name_or_path", "unknown") if tokenizer is not None else "unknown"
    card = f"""---
license: agpl-3.0
library_name: mcr-attention
tags:
  - mcr-attention
  - language-model
  - recurrent
  - linear-attention
  - pytorch
  - bueorm
language:
  - en
---

# {repo_id.split("/")[-1]}

MCR-Attention V4.0 — Multi-Scale Compressed Recurrent Attention.

**Architecture**: K multi-scale linear-recurrent memory scales (unbounded soft windows) + a tiny 1xK attention router, stacked into {config.num_layers} blocks. O(N) training, O(1) per-token streaming. Linear cost everywhere:
O(N) training, O(1) per-token streaming inference.

| Parameter | Value |
|-----------|-------|
| Parameters | {n:,} ({n/1e6:.1f}M) |
| num_layers | {config.num_layers} |
| d_model | {config.d_model} |
| d_state | {config.d_state} |
| num_scales | {config.num_scales} |
| scale_lengths | {config.scale_lengths} |
| vocab_size | {config.vocab_size} |
| ffn_type | {config.ffn_type} |
| tokenizer | {tok_name} |

## Usage

```python
from mcr_attention.hf import from_pretrained
model = from_pretrained("{repo_id}")
text = model.generate_text("Once upon a time", max_new_tokens=200, temperature=0.8, top_p=0.9)
print(text)
```

## License

GNU AGPL-3.0-or-later. Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM).
"""
    with open(os.path.join(save_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(card)
