"""Tests for the V2/V3 compatibility layer and V2->V4 / V3->V4 conversion."""

import json

import pytest
import torch

from mcr_attention.config import MCRConfig
from mcr_attention.legacy import MCRAttentionModelV2
from mcr_attention.model import MCRModel
from mcr_attention.api import save_model, load_model, _detect_arch
from mcr_attention.compat import convert_v2_to_v4, convert_v3_to_v4


V2_DICT = dict(
    vocab_size=256, d_model=64, d_state=32, num_scales=3, scale_min=8, scale_factor=2,
    rope_base=10000.0, dropout=0.0, use_input_gate=True, tie_embeddings=False,
    mlp_hidden=128, max_seq_len=64,
)


def _v2_config():
    return MCRConfig(**V2_DICT)


def _v4_config(num_layers=2):
    return MCRConfig(
        vocab_size=256, d_model=64, d_state=32, num_scales=3, num_layers=num_layers,
        scale_min=8, scale_factor=2, dropout=0.0, mlp_hidden=0, ffn_hidden=0, max_seq_len=64,
    )


class TestVersionDetection:
    def test_v2_dict_detected(self):
        assert _detect_arch(V2_DICT) == "v2"

    def test_v3_dict_detected(self):
        d = dict(V2_DICT, arch_version="3.0.0", num_layers=4)
        assert _detect_arch(d) == "v3"

    def test_v4_dict_detected(self):
        d = dict(V2_DICT, arch_version="4.0.0", num_layers=4)
        assert _detect_arch(d) == "v4"


class TestV2LegacyModel:
    def test_v2_model_forward_shape(self):
        m = MCRAttentionModelV2(_v2_config()).eval()
        ids = torch.randint(0, 256, (2, 16))
        assert m(ids).shape == (2, 256)  # V2 returns next-token [B, vocab]

    def test_v2_streaming(self):
        m = MCRAttentionModelV2(_v2_config()).eval()
        states = m.init_stream_states(2)
        ids = torch.randint(0, 256, (2, 1))
        logits, new_states = m.stream_step(ids, states, 0)
        assert logits.shape == (2, 256)


class TestRoundtripSaveLoad:
    def test_v2_save_then_load_returns_v2(self, tmp_path):
        m = MCRAttentionModelV2(_v2_config())
        path = tmp_path / "v2model"
        save_model(m, str(path))
        loaded = load_model(str(path))
        assert isinstance(loaded, MCRAttentionModelV2)
        for (k1, v1), (k2, v2) in zip(m.state_dict().items(), loaded.state_dict().items()):
            assert torch.allclose(v1, v2)

    def test_v4_save_then_load_returns_v4(self, tmp_path):
        cfg = _v4_config()
        m = MCRModel(cfg)
        path = tmp_path / "v4model"
        save_model(m, str(path))
        with open(path / "config.json") as f:
            assert json.load(f)["arch_version"] == "4.0.0"
        loaded = load_model(str(path))
        assert isinstance(loaded, MCRModel)
        ids = torch.randint(0, 256, (1, 8))
        with torch.no_grad():
            assert torch.allclose(m(ids), loaded(ids), atol=1e-6)

    def test_v3_checkpoint_loads_into_v4_identical_math(self, tmp_path):
        """A V3-style checkpoint (per-scale keys, arch 3.0.0) must load into
        the V4 model with the same math."""
        cfg = _v4_config()
        m = MCRModel(cfg)
        path = tmp_path / "v3model"
        path.mkdir(parents=True, exist_ok=True)
        # Save with a V3-style config + V3-style (per-scale) state dict.
        v3_dict = {k: v for k, v in cfg.__dict__.items() if not k.startswith("__")}
        v3_dict["arch_version"] = "3.0.0"
        with open(path / "config.json", "w") as f:
            json.dump(v3_dict, f)
        # Build a V3-style state dict from the V4 one (unstack scales).
        sd = m.state_dict()
        v3_sd = {}
        for k, v in sd.items():
            if ".memory." in k and k.endswith(("lambda_param", "B_weight", "gate_weight", "gate_bias", "out_weight")):
                prefix, param = k.rsplit(".", 1)
                for i in range(cfg.num_scales):
                    v3_sd[f"{prefix}.scales.{i}.{_V3_PARAM[param]}"] = v[i]
            elif k.endswith(".ffn.w_gu.weight"):
                h = v.shape[0] // 2
                v3_sd[k.replace("w_gu.weight", "w_gate.weight")] = v[:h]
                v3_sd[k.replace("w_gu.weight", "w_up.weight")] = v[h:]
            else:
                v3_sd[k] = v
        torch.save(v3_sd, path / "model.pt")

        loaded = load_model(str(path))
        assert isinstance(loaded, MCRModel)
        ids = torch.randint(0, 256, (1, 16))
        with torch.no_grad():
            assert torch.allclose(m(ids), loaded(ids), atol=1e-5), (
                (m(ids) - loaded(ids)).abs().max().item()
            )


_V3_PARAM = {
    "lambda_param": "lambda_param",
    "B_weight": "B_matrix.weight",
    "gate_weight": "gate_proj.weight",
    "gate_bias": "gate_proj.bias",
    "out_weight": "out_proj.weight",
}


class TestV2ToV4Conversion:
    def test_convert_produces_loadable_v4(self, tmp_path):
        m = MCRAttentionModelV2(_v2_config())
        src = tmp_path / "src"
        save_model(m, str(src))
        dst = tmp_path / "dst"
        converted = convert_v2_to_v4(str(src), str(dst), num_layers=1)
        assert isinstance(converted, MCRModel)
        loaded = load_model(str(dst))
        assert isinstance(loaded, MCRModel)
        # embedding weights transferred (identical)
        assert torch.allclose(
            m.embedding.token_embedding.weight, loaded.embedding.token_embedding.weight
        )
        # V2 memory weights transferred into the stacked V4 layout
        assert torch.allclose(
            m.memory.scales[0].B_matrix.weight, loaded.blocks[0].memory.B_weight[0], atol=1e-6
        )

    def test_convert_rejects_v3(self, tmp_path):
        cfg = _v4_config()
        src = tmp_path / "v3src"
        save_model(MCRModel(cfg), str(src))
        with pytest.raises(ValueError):
            convert_v2_to_v4(str(src), str(tmp_path / "out"))


class TestV3ToV4Conversion:
    def test_convert_v3_dir_to_v4(self, tmp_path):
        """convert_v3_to_v4 must produce a V4 model identical to the V3 one."""
        cfg = _v4_config()
        m = MCRModel(cfg)
        src = tmp_path / "v3src"
        src.mkdir(parents=True, exist_ok=True)
        v3_dict = {k: v for k, v in cfg.__dict__.items() if not k.startswith("__")}
        v3_dict["arch_version"] = "3.0.0"
        with open(src / "config.json", "w") as f:
            json.dump(v3_dict, f)
        sd = m.state_dict()
        v3_sd = {}
        for k, v in sd.items():
            if ".memory." in k and k.endswith(("lambda_param", "B_weight", "gate_weight", "gate_bias", "out_weight")):
                prefix, param = k.rsplit(".", 1)
                for i in range(cfg.num_scales):
                    v3_sd[f"{prefix}.scales.{i}.{_V3_PARAM[param]}"] = v[i]
            elif k.endswith(".ffn.w_gu.weight"):
                h = v.shape[0] // 2
                v3_sd[k.replace("w_gu.weight", "w_gate.weight")] = v[:h]
                v3_sd[k.replace("w_gu.weight", "w_up.weight")] = v[h:]
            else:
                v3_sd[k] = v
        torch.save(v3_sd, src / "model.pt")

        dst = tmp_path / "dst"
        converted = convert_v3_to_v4(str(src), str(dst))
        loaded = load_model(str(dst))
        ids = torch.randint(0, 256, (2, 12))
        with torch.no_grad():
            assert torch.allclose(m(ids), loaded(ids), atol=1e-5), (
                (m(ids) - loaded(ids)).abs().max().item()
            )
