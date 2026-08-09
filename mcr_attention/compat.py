# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Compatibility utilities: load V2 models and migrate them to V3.

V2 models keep working bit-exact via :mod:`mcr_attention.legacy`. This module
additionally provides :func:`convert_v2_to_v3`, which remaps a V2 checkpoint
into a V3 model (1 block by default). Because V3 adds a per-block feed-forward
network and final norm that did not exist in V2, the conversion is a **warm
start** (transferable weights are copied; new weights are freshly initialized)
rather than a bit-exact transformation. The transferred embedding, memory,
router and head weights give the migrated model a strong starting point.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from mcr_attention.api import _is_v3_config, save_model
from mcr_attention.config import MCRConfig
from mcr_attention.model import MCRModel

# V2 router had a single internal norm; in V3 it maps to block0's first norm.
_RENAME = {
    "memory.scales.": "blocks.0.memory.scales.",
    "router.W_q.": "blocks.0.router.W_q.",
    "router.W_k.": "blocks.0.router.W_k.",
    "router.W_v.": "blocks.0.router.W_v.",
    "router.W_o.": "blocks.0.router.W_o.",
    "router.norm.weight": "blocks.0.norm1.weight",
}


def _remap_key(key: str) -> str | None:
    for old, new in _RENAME.items():
        if key.startswith(old) or key == old:
            return key.replace(old, new, 1)
    return key  # embedding.* and head.* keep their names


def convert_v2_to_v3(
    src_path: str,
    dst_path: str,
    num_layers: int = 1,
    ffn_hidden: int = 0,
) -> MCRModel:
    """Convert a V2 model directory into a V3 model directory.

    Args:
        src_path: Directory with a V2 ``config.json`` + ``model.pt``.
        dst_path: Output directory for the V3 model.
        num_layers: Number of V3 blocks (1 keeps it closest to V2). Blocks
            beyond the first are freshly initialized.
        ffn_hidden: Feed-forward inner size (0 = auto).

    Returns:
        The converted V3 :class:`MCRModel`.
    """
    src = Path(src_path)
    with open(src / "config.json", "r", encoding="utf-8") as f:
        v2_dict = json.load(f)
    if _is_v3_config(v2_dict):
        raise ValueError(f"{src_path} is already a V3 model (arch_version/num_layers present).")

    v3_dict = dict(v2_dict)
    v3_dict["num_layers"] = num_layers
    v3_dict["ffn_hidden"] = ffn_hidden
    v3_dict["arch_version"] = "3.0.0"
    v3_dict.setdefault("use_rope", True)
    v3_dict.setdefault("init_scales_geometric", False)  # don't overwrite learned decays
    config = MCRConfig(**v3_dict)
    model = MCRModel(config)

    v2_state = torch.load(src / "model.pt", map_location="cpu", weights_only=True)
    v3_state = model.state_dict()
    remapped = {}
    skipped = []
    for k, v in v2_state.items():
        nk = _remap_key(k)
        if nk in v3_state and v3_state[nk].shape == v.shape:
            remapped[nk] = v
        else:
            skipped.append(k)

    missing, unexpected = model.load_state_dict(remapped, strict=False)
    save_model(
        model,
        dst_path,
        metadata={
            "converted_from": "v2",
            "source": str(src),
            "num_layers": num_layers,
            "copied_keys": len(remapped),
            "skipped_keys": skipped,
        },
    )
    print(f"Converted V2 -> V3: {len(remapped)} tensors copied, {len(skipped)} skipped.")
    if skipped:
        print(f"  Skipped (no V3 match): {skipped[:8]}{'...' if len(skipped) > 8 else ''}")
    return model


# Friendly alias.
migrate_v2_to_v3 = convert_v2_to_v3
