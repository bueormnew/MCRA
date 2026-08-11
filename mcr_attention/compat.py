# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Compatibility utilities: load V2/V3 checkpoints and migrate them to V4.

* V2 models keep working **bit-exact** via :mod:`mcr_attention.legacy`.
* V3 checkpoints load into V4 **automatically** (``load_model`` calls
  :func:`_v3_to_v4_state_dict`): the V4 architecture computes the same math as
  V3, so the remap is a pure reshape/stack of existing weights — no random
  initialization — and the loaded model behaves identically to the saved one.
* :func:`convert_v2_to_v4` migrates a V2 checkpoint into a V4 model
  (warm start: transferable weights are copied, new V4 weights such as the
  per-block FFN are freshly initialized).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from mcr_attention.api import _detect_arch, save_model
from mcr_attention.config import MCRConfig
from mcr_attention.model import MCRModel

# --------------------------------------------------------------------------- V3 -> V4

# V3 memory stored K scales as a ModuleList; V4 stacks them into [K, ...] tensors.
_V3_SCALE_PARAM_TO_V4 = {
    "lambda_param": "lambda_param",
    "B_matrix.weight": "B_weight",
    "gate_proj.weight": "gate_weight",
    "gate_proj.bias": "gate_bias",
    "out_proj.weight": "out_weight",
}

def _v3_to_v4_state_dict(v3_state: dict, config: MCRConfig) -> dict:
    """Remap a V3 state dict into the V4 layout (pure reshape/stack — bit-exact math).

    Returns a new dict with V4 keys; any key that cannot be mapped is dropped.
    """
    K = config.num_scales
    buckets: dict[str, list] = {}  # target key -> list of K per-scale tensors
    direct: dict[str, torch.Tensor] = {}
    missing: list[str] = []

    for key, value in v3_state.items():
        parts = key.split(".")
        # Per-scale memory keys: ...memory.scales.<k>.<param>
        if "scales" in parts:
            try:
                si = parts.index("scales")
                k = int(parts[si + 1])
                param = ".".join(parts[si + 2:])
                target = _V3_SCALE_PARAM_TO_V4.get(param)
                if target is None:
                    missing.append(key)
                    continue
                prefix = ".".join(parts[:si])  # e.g. "blocks.0.memory"
                buckets.setdefault(f"{prefix}.{target}", [None] * K)[k] = value
            except (ValueError, IndexError):
                missing.append(key)
            continue
        # FFN fusion: w_gate.weight + w_up.weight -> w_gu.weight.
        # Only the w_gate entry does the work; w_up is consumed here too.
        if key.endswith(".ffn.w_up.weight"):
            continue  # handled together with its w_gate sibling
        if key.endswith(".ffn.w_gate.weight"):
            sibling = key.replace("w_gate.weight", "w_up.weight")
            if sibling in v3_state:
                target = key.replace("w_gate.weight", "w_gu.weight")
                direct[target] = torch.cat([value, v3_state[sibling]], dim=0)
            else:
                missing.append(key)
            continue
        if key.endswith(".ffn.w_down.weight"):
            direct[key] = value
            continue
        # Everything else keeps its name (router, norms, embedding, head, norm_f).
        if key in direct:
            missing.append(key)
            continue
        direct[key] = value

    v4 = dict(direct)
    for key, bucket in buckets.items():
        if any(v is None for v in bucket):
            missing.append(key)
            continue
        v4[key] = torch.stack(bucket, dim=0)
    if missing:
        print(f"  [compat] {len(missing)} V3 keys had no V4 match and were skipped: {missing[:6]}")
    return v4


def _load_v4_state_dict(state: dict, config: MCRConfig) -> dict:
    """Normalize a state dict for a V4 :class:`MCRModel` (identity for V4 keys)."""
    return dict(state)


# --------------------------------------------------------------------------- V2 -> V4

def _v2_to_v4_state_dict(v2_state: dict, config: MCRConfig) -> dict:
    """Remap a V2 state dict into V4 (warm start: V2's single block + head)."""
    K = config.num_scales
    v4: dict = {}
    missing: list[str] = []

    for key, value in v2_state.items():
        if key.startswith("memory.scales."):
            rest = key[len("memory.scales."):]
            k_str, param = rest.split(".", 1)
            k = int(k_str)
            target = _V3_SCALE_PARAM_TO_V4.get(param)
            if target is None:
                missing.append(key)
                continue
            v4.setdefault(f"blocks.0.memory.{target}", [None] * K)[k] = value
            continue
        if key.startswith("router."):
            if key == "router.norm.weight":
                v4["blocks.0.norm1.weight"] = value
                continue
            v4[key.replace("router.", "blocks.0.router.", 1)] = value
            continue
        if key.startswith(("embedding.", "head.", "norm_f.")):
            v4[key] = value
            continue
        missing.append(key)

    final: dict = {}
    for key, value in v4.items():
        if isinstance(value, list):
            if any(v is None for v in value):
                missing.append(key)
                continue
            final[key] = torch.stack(value, dim=0)
        else:
            final[key] = value
    if missing:
        print(f"  [compat] {len(missing)} V2 keys had no V4 match and were skipped: {missing[:6]}")
    return final


# --------------------------------------------------------------------------- public API


def convert_v2_to_v4(
    src_path: str,
    dst_path: str,
    num_layers: int = 1,
    ffn_hidden: int = 0,
) -> MCRModel:
    """Convert a V2 model directory into a V4 model directory (warm start).

    Args:
        src_path: Directory with a V2 ``config.json`` + ``model.pt``.
        dst_path: Output directory for the V4 model.
        num_layers: Number of V4 blocks (1 keeps it closest to V2). Blocks
            beyond the first are freshly initialized.
        ffn_hidden: Feed-forward inner size (0 = auto).

    Returns:
        The converted V4 :class:`MCRModel`.
    """
    src = Path(src_path)
    with open(src / "config.json", "r", encoding="utf-8") as f:
        v2_dict = json.load(f)
    if _detect_arch(v2_dict) != "v2":
        raise ValueError(f"{src_path} is not a V2 model (arch={_detect_arch(v2_dict)}).")

    v4_dict = dict(v2_dict)
    v4_dict["num_layers"] = num_layers
    v4_dict["ffn_hidden"] = ffn_hidden
    v4_dict["arch_version"] = "4.1.0"
    v4_dict.setdefault("use_rope", True)
    v4_dict.setdefault("init_scales_geometric", False)  # don't overwrite learned decays
    config = MCRConfig(**v4_dict)
    model = MCRModel(config)

    v2_state = torch.load(src / "model.pt", map_location="cpu", weights_only=True)
    remapped = _v2_to_v4_state_dict(v2_state, config)
    missing, unexpected = model.load_state_dict(remapped, strict=False)
    save_model(
        model,
        dst_path,
        metadata={
            "converted_from": "v2",
            "source": str(src),
            "num_layers": num_layers,
            "copied_keys": len(remapped),
            "skipped_keys": list(missing) + list(unexpected),
        },
    )
    print(f"Converted V2 -> V4: {len(remapped)} tensors copied, "
          f"{len(missing) + len(unexpected)} skipped.")
    return model


def convert_v3_to_v4(src_path: str, dst_path: str) -> MCRModel:
    """Convert a V3 model directory into a V4 model directory.

    The remap is a pure reshape/stack of existing weights (the V3 and V4
    architectures compute the same math), so the migrated model behaves
    identically to the original V3 model.

    Args:
        src_path: Directory with a V3 ``config.json`` + ``model.pt``.
        dst_path: Output directory for the V4 model.

    Returns:
        The converted V4 :class:`MCRModel`.
    """
    src = Path(src_path)
    with open(src / "config.json", "r", encoding="utf-8") as f:
        v3_dict = json.load(f)
    if _detect_arch(v3_dict) != "v3":
        raise ValueError(f"{src_path} is not a V3 model (arch={_detect_arch(v3_dict)}).")

    v4_dict = dict(v3_dict)
    v4_dict["arch_version"] = "4.1.0"
    config = MCRConfig(**v4_dict)
    model = MCRModel(config)

    v3_state = torch.load(src / "model.pt", map_location="cpu", weights_only=True)
    remapped = _v3_to_v4_state_dict(v3_state, config)
    missing, unexpected = model.load_state_dict(remapped, strict=False)
    save_model(
        model,
        dst_path,
        metadata={
            "converted_from": "v3",
            "source": str(src),
            "copied_keys": len(remapped),
            "skipped_keys": list(missing) + list(unexpected),
        },
    )
    print(f"Converted V3 -> V4: {len(remapped)} tensors copied, "
          f"{len(missing) + len(unexpected)} skipped.")
    return model


# Backward-friendly aliases (old names still work).
convert_v2_to_v3 = convert_v2_to_v4
migrate_v2_to_v3 = convert_v2_to_v4
migrate_v2_to_v4 = convert_v2_to_v4
