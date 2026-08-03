# SPDX-License-Identifier: BUEORM-MCR-CRL-1.0
# Copyright © 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# BUEORM MCR-Attention Community & Research License v1.0 — Non-commercial use only.
# Contact: dalusx64@gmail.com | GitHub: bueormnew
"""HuggingFace Hub integration for MCR-Attention.

This module enables seamless use of MCR-Attention models with the HuggingFace
ecosystem: push/pull from Hub, use in Spaces, pipeline compatibility,
and AutoModel-style loading.

Usage:
    # Push a trained model to HuggingFace Hub
    from mcr_attention.hf import push_to_hub
    push_to_hub(model, "username/my-mcr-model", tokenizer_name="gpt2")

    # Load from Hub (anywhere, no local files needed)
    from mcr_attention.hf import from_pretrained
    model = from_pretrained("username/my-mcr-model")

    # Use like a HuggingFace model in a pipeline-style way
    from mcr_attention.hf import MCRAttentionForHF
    hf_model = MCRAttentionForHF.from_pretrained("username/my-mcr-model")
    text = hf_model.generate_text("Once upon a time", max_new_tokens=200)

    # For HuggingFace Spaces (Gradio)
    from mcr_attention.hf import MCRAttentionForHF
    model = MCRAttentionForHF.from_pretrained("username/my-mcr-model")
    # model.generate_text() is ready to use in gr.Interface

Requirements:
    pip install mcr-attention[hf]
    # or:
    pip install transformers huggingface-hub
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch

from mcr_attention.config import MCRAttentionConfig
from mcr_attention.model import MCRAttentionModel
from mcr_attention.api import GenerationConfig, generate as _generate_tokens, save_model, load_model


# ─────────────────────────────────────────────────────────────────────────────
# HuggingFace-compatible wrapper class
# ─────────────────────────────────────────────────────────────────────────────

class MCRAttentionForHF:
    """HuggingFace-compatible wrapper for MCRAttentionModel.

    Provides a familiar HuggingFace-style interface so that MCR-Attention
    models can be used in Spaces, pipelines, and any HF tooling without
    requiring knowledge of the internal API.

    Example (Gradio Space):
        from mcr_attention.hf import MCRAttentionForHF
        from transformers import AutoTokenizer

        model = MCRAttentionForHF.from_pretrained("bueorm/my-model")
        tokenizer = AutoTokenizer.from_pretrained("gpt2")

        def predict(prompt):
            return model.generate_text(prompt, max_new_tokens=200)

        import gradio as gr
        gr.Interface(fn=predict, inputs="text", outputs="text").launch()
    """

    def __init__(self, model: MCRAttentionModel, tokenizer=None, config: MCRAttentionConfig = None):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or model.config
        self._device = next(model.parameters()).device

    # ── Constructors ──────────────────────────────────────────────────────────

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_path: str,
        tokenizer_name: str | None = None,
        device: str = "auto",
        revision: str | None = None,
        cache_dir: str | None = None,
        **kwargs,
    ) -> "MCRAttentionForHF":
        """Load MCR-Attention model from HuggingFace Hub or local path.

        Args:
            repo_id_or_path: HuggingFace repo ID (e.g. "bueorm/my-model")
                             or local directory path.
            tokenizer_name: Optional tokenizer name to load alongside the model
                            (e.g. "gpt2"). If None, looks for tokenizer_info.json
                            in the repo.
            device: Device to load onto ("auto", "cpu", "cuda", "mps").
            revision: Optional Hub revision (branch, tag, or commit hash).
            cache_dir: Optional local cache directory for Hub downloads.

        Returns:
            MCRAttentionForHF instance ready for inference.

        Example:
            model = MCRAttentionForHF.from_pretrained("bueorm/tinystories-mcr")
        """
        # Resolve device
        if device == "auto":
            device = _auto_device()

        # Try to determine if it's a Hub repo or local path
        local_path = Path(repo_id_or_path)
        if local_path.exists() and local_path.is_dir():
            model_dir = str(local_path)
        else:
            model_dir = _download_from_hub(repo_id_or_path, revision=revision, cache_dir=cache_dir)

        # Load the MCR-Attention model
        model = load_model(model_dir, device=device)

        # Try to load tokenizer
        tokenizer = None
        if tokenizer_name:
            tokenizer = _load_tokenizer(tokenizer_name)
        else:
            # Look for tokenizer_info.json
            tok_info_path = os.path.join(model_dir, "tokenizer_info.json")
            if os.path.exists(tok_info_path):
                with open(tok_info_path) as f:
                    tok_info = json.load(f)
                tok_name = tok_info.get("name") or tok_info.get("tokenizer_name")
                if tok_name:
                    tokenizer = _load_tokenizer(tok_name)

        return cls(model, tokenizer=tokenizer, config=model.config)

    @classmethod
    def from_model(cls, model: MCRAttentionModel, tokenizer=None) -> "MCRAttentionForHF":
        """Wrap an already-loaded MCRAttentionModel.

        Args:
            model: Trained MCRAttentionModel instance.
            tokenizer: Optional tokenizer.

        Returns:
            MCRAttentionForHF wrapper.
        """
        return cls(model, tokenizer=tokenizer)

    # ── Core generation ───────────────────────────────────────────────────────

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        do_sample: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        """Generate token IDs from input_ids tensor (HuggingFace-style interface).

        Args:
            input_ids: Input token tensor of shape [1, N] or [N].
            max_new_tokens: Number of new tokens to generate.
            temperature: Sampling temperature. Set to 0 for greedy.
            top_k: Top-k filtering (0 = disabled).
            top_p: Nucleus sampling threshold.
            repetition_penalty: Penalty for repeated tokens.
            do_sample: If False, uses greedy decoding (temperature=0).

        Returns:
            Tensor of shape [1, N + max_new_tokens] — input + generated tokens.
        """
        if input_ids.dim() == 2:
            prompt = input_ids[0].tolist()
        else:
            prompt = input_ids.tolist()

        gen_config = GenerationConfig(
            max_tokens=max_new_tokens,
            temperature=0.0 if not do_sample else temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )

        generated = _generate_tokens(self.model, prompt=prompt, config=gen_config)
        all_tokens = prompt + generated
        return torch.tensor([all_tokens], dtype=torch.long)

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
        """Generate text from a string prompt (convenience method).

        Requires a tokenizer to be loaded (set via tokenizer_name in
        from_pretrained, or passed to __init__).

        Args:
            prompt: Input text string.
            max_new_tokens: Number of tokens to generate.
            temperature: Sampling temperature.
            top_k: Top-k filtering.
            top_p: Nucleus sampling threshold.
            repetition_penalty: Penalty for repeated tokens.
            do_sample: If False, greedy decoding.

        Returns:
            Full generated text (prompt + continuation).

        Example:
            text = model.generate_text("Once upon a time", max_new_tokens=150)
        """
        if self.tokenizer is None:
            raise RuntimeError(
                "No tokenizer loaded. Pass tokenizer_name= to from_pretrained(), "
                "or load one and set model.tokenizer = your_tokenizer."
            )

        prompt_ids = self.tokenizer.encode(prompt)
        gen_config = GenerationConfig(
            max_tokens=max_new_tokens,
            temperature=0.0 if not do_sample else temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        generated_ids = _generate_tokens(self.model, prompt=prompt_ids, config=gen_config)
        return self.tokenizer.decode(prompt_ids + generated_ids, skip_special_tokens=True)

    def __call__(self, *args, **kwargs):
        """Forward pass — delegates to the underlying MCRAttentionModel."""
        return self.model(*args, **kwargs)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save_pretrained(self, save_directory: str, **kwargs) -> None:
        """Save model in HuggingFace-style directory.

        Creates:
            save_directory/config.json      — model config
            save_directory/model.pt         — model weights
            save_directory/metadata.json    — training metadata if available
            save_directory/tokenizer_info.json — tokenizer name if available

        Args:
            save_directory: Local directory path to save to.

        Example:
            model.save_pretrained("./my-model-local")
        """
        save_model(self.model, save_directory)

        # Save tokenizer info if present
        if self.tokenizer is not None:
            tok_name = getattr(self.tokenizer, "name_or_path", None) or \
                       getattr(self.tokenizer, "_tokenizer_name", None) or "unknown"
            tok_info_path = os.path.join(save_directory, "tokenizer_info.json")
            with open(tok_info_path, "w") as f:
                json.dump({"name": tok_name, "vocab_size": self.config.vocab_size}, f, indent=2)

        print(f"Model saved to {save_directory}")

    def push_to_hub(
        self,
        repo_id: str,
        commit_message: str = "Upload MCR-Attention model",
        private: bool = False,
        token: str | None = None,
        **kwargs,
    ) -> str:
        """Push model to HuggingFace Hub.

        Args:
            repo_id: Hub repo ID, e.g. "username/my-model".
            commit_message: Commit message for the upload.
            private: If True, creates a private repository.
            token: HuggingFace token (uses HF_TOKEN env var if None).

        Returns:
            URL of the model on HuggingFace Hub.

        Example:
            url = model.push_to_hub("bueorm/tinystories-mcr")
            print(f"Model uploaded: {url}")
        """
        return push_to_hub(
            self.model,
            repo_id=repo_id,
            tokenizer=self.tokenizer,
            commit_message=commit_message,
            private=private,
            token=token,
        )

    # ── Properties ────────────────────────────────────────────────────────────

    def eval(self):
        """Set model to evaluation mode."""
        self.model.eval()
        return self

    def train(self):
        """Set model to training mode."""
        self.model.train()
        return self

    def to(self, device):
        """Move model to device."""
        self.model = self.model.to(device)
        self._device = device
        return self

    def parameters(self):
        """Return model parameters (for optimizers)."""
        return self.model.parameters()

    def named_parameters(self):
        return self.model.named_parameters()

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, state_dict, strict=True):
        return self.model.load_state_dict(state_dict, strict=strict)

    @property
    def device(self):
        return self._device

    def __repr__(self):
        num_params = sum(p.numel() for p in self.model.parameters())
        return (
            f"MCRAttentionForHF(\n"
            f"  params={num_params:,} ({num_params/1e6:.1f}M)\n"
            f"  d_model={self.config.d_model}, d_state={self.config.d_state}\n"
            f"  num_scales={self.config.num_scales}, vocab_size={self.config.vocab_size}\n"
            f"  device={self._device}\n"
            f")"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Module-level functions (convenience API)
# ─────────────────────────────────────────────────────────────────────────────

def push_to_hub(
    model: MCRAttentionModel,
    repo_id: str,
    tokenizer=None,
    commit_message: str = "Upload MCR-Attention model",
    private: bool = False,
    token: str | None = None,
    metadata: dict | None = None,
) -> str:
    """Push an MCR-Attention model to HuggingFace Hub.

    Args:
        model: Trained MCRAttentionModel instance.
        repo_id: Hub repository ID, e.g. "username/model-name".
        tokenizer: Optional tokenizer to save alongside the model.
        commit_message: Commit message for the upload.
        private: Whether to make the repository private.
        token: HuggingFace API token. Uses HF_TOKEN env var if None.
        metadata: Optional dict of extra metadata to save.

    Returns:
        URL of the uploaded model on HuggingFace Hub.

    Raises:
        ImportError: If huggingface-hub is not installed.

    Example:
        from mcr_attention.hf import push_to_hub
        push_to_hub(model, "bueorm/tinystories-mcr-attention", tokenizer_name="gpt2")
    """
    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError:
        raise ImportError(
            "huggingface-hub is required to push to Hub.\n"
            "Install it with: pip install mcr-attention[hf]\n"
            "or: pip install huggingface-hub"
        )

    api = HfApi(token=token)

    # Create repo if it doesn't exist
    try:
        create_repo(repo_id, private=private, token=token, exist_ok=True)
    except Exception as e:
        print(f"Warning: Could not create repo: {e}")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Save model files to temp dir
        save_model(model, tmpdir, metadata=metadata)

        # Save tokenizer info if provided
        if tokenizer is not None:
            tok_name = getattr(tokenizer, "name_or_path", None) or "unknown"
            tok_info_path = os.path.join(tmpdir, "tokenizer_info.json")
            with open(tok_info_path, "w") as f:
                json.dump({
                    "name": tok_name,
                    "vocab_size": model.config.vocab_size,
                }, f, indent=2)

        # Create model card
        _write_model_card(tmpdir, model, repo_id, tokenizer)

        # Upload all files
        api.upload_folder(
            folder_path=tmpdir,
            repo_id=repo_id,
            commit_message=commit_message,
        )

    url = f"https://huggingface.co/{repo_id}"
    print(f"Model uploaded to: {url}")
    return url


def from_pretrained(
    repo_id_or_path: str,
    tokenizer_name: str | None = None,
    device: str = "auto",
    revision: str | None = None,
    cache_dir: str | None = None,
) -> MCRAttentionForHF:
    """Load an MCR-Attention model from HuggingFace Hub or local path.

    This is the primary entry point for loading models — equivalent to
    `MCRAttentionForHF.from_pretrained()` but as a module-level function.

    Args:
        repo_id_or_path: HuggingFace repo ID (e.g. "bueorm/my-model")
                         or local directory path.
        tokenizer_name: Tokenizer to load (e.g. "gpt2"). Auto-detected if None.
        device: Device to load model onto ("auto", "cpu", "cuda", "mps").
        revision: Optional Hub revision (branch, tag, or commit).
        cache_dir: Optional cache directory for Hub downloads.

    Returns:
        MCRAttentionForHF instance ready for inference.

    Example:
        from mcr_attention.hf import from_pretrained
        model = from_pretrained("bueorm/tinystories-mcr")
        text = model.generate_text("Once upon a time")
    """
    return MCRAttentionForHF.from_pretrained(
        repo_id_or_path,
        tokenizer_name=tokenizer_name,
        device=device,
        revision=revision,
        cache_dir=cache_dir,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _auto_device() -> str:
    """Auto-detect best available device."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_tokenizer(tokenizer_name: str):
    """Load a tokenizer by name using transformers."""
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer
    except ImportError:
        raise ImportError(
            "transformers is required to load tokenizers.\n"
            "Install it with: pip install mcr-attention[hf]\n"
            "or: pip install transformers"
        )
    except Exception as e:
        print(f"Warning: Could not load tokenizer '{tokenizer_name}': {e}")
        return None


def _download_from_hub(
    repo_id: str,
    revision: str | None = None,
    cache_dir: str | None = None,
) -> str:
    """Download model files from HuggingFace Hub and return local directory."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ImportError(
            "huggingface-hub is required to download from Hub.\n"
            "Install it with: pip install mcr-attention[hf]\n"
            "or: pip install huggingface-hub"
        )

    print(f"Downloading model from Hub: {repo_id} ...")
    local_dir = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        cache_dir=cache_dir,
        ignore_patterns=["*.md", "*.gitattributes"],
    )
    print(f"Downloaded to: {local_dir}")
    return local_dir


def _write_model_card(save_dir: str, model: MCRAttentionModel, repo_id: str, tokenizer=None):
    """Write a README.md (model card) to the save directory."""
    config = model.config
    num_params = sum(p.numel() for p in model.parameters())
    tok_name = "unknown"
    if tokenizer is not None:
        tok_name = getattr(tokenizer, "name_or_path", "unknown")

    card = f"""---
license: other
license_name: bueorm-mcr-crl-1.0
license_link: https://github.com/bueormnew/MCRA/blob/main/LICENSE
library_name: mcr-attention
tags:
  - mcr-attention
  - language-model
  - recurrent
  - pytorch
  - bueorm
language:
  - en
---

# {repo_id.split("/")[-1]}

MCR-Attention V2.0 model — Multi-Scale Compressed Recurrent Attention.

**Architecture**: MCR-Attention replaces quadratic self-attention with K independent
recurrent memory scales and a lightweight 1×K attention router. Inference is O(1)
per token regardless of context length.

## Model Details

| Parameter | Value |
|-----------|-------|
| Parameters | {num_params:,} ({num_params/1e6:.1f}M) |
| d_model | {config.d_model} |
| d_state | {config.d_state} |
| num_scales | {config.num_scales} |
| scale_lengths | {config.scale_lengths} |
| vocab_size | {config.vocab_size} |
| mlp_hidden | {config.mlp_hidden} |
| tokenizer | {tok_name} |

## Usage

```python
from mcr_attention.hf import from_pretrained

model = from_pretrained("{repo_id}")

# Generate text
text = model.generate_text(
    "Once upon a time",
    max_new_tokens=200,
    temperature=0.8,
    top_p=0.9,
)
print(text)
```

## HuggingFace Spaces (Gradio)

```python
from mcr_attention.hf import from_pretrained
import gradio as gr

model = from_pretrained("{repo_id}")

def generate(prompt, max_tokens=200, temperature=0.8):
    return model.generate_text(prompt, max_new_tokens=max_tokens, temperature=temperature)

gr.Interface(
    fn=generate,
    inputs=[
        gr.Textbox(label="Prompt", value="Once upon a time"),
        gr.Slider(50, 500, value=200, label="Max tokens"),
        gr.Slider(0.1, 1.5, value=0.8, label="Temperature"),
    ],
    outputs=gr.Textbox(label="Generated text"),
    title="MCR-Attention Text Generation",
).launch()
```

## License

BUEORM MCR-Attention Community & Research License v1.0
Non-commercial use only.
Copyright © 2026 Gerson Fabian Buenahora Ormaza (BUEORM).
For commercial licensing: dalusx64@gmail.com
"""

    with open(os.path.join(save_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(card)
