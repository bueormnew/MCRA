"""Tests for the V2 compatibility layer and V2->V3 conversion."""

import json

import pytest
import torch

from mcr_attention.config import MCRConfig
from mcr_attention.legacy import MCRAttentionModelV2
from mcr_attention.model import MCRModel
from mcr_attention.api import save_model, load_model, _is_v3_config
from mcr_attention.compat import convert_v2_to_v3


V2_DICT = dict(
    vocab_size=256, d_model=64, d_state=32, num_scales=3, scale_min=8, scale_factor=2,
    rope_base=10000.0, dropout=0.0, use_input_gate=True, tie_embeddings=False,
    mlp_hidden=128, max_seq_len=64,
)


def _v2_config():
    return MCRConfig(**V2_DICT)


class TestVersionDetection:
    def test_v2_dict_is_not_v3(self):
        assert not _is_v3_config(V2_DICT)

    def test_v3_dict_detected(self):
        d = dict(V2_DICT, arch_version="3.0.0", num_layers=4)
        assert _is_v3_config(d)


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
        # weights identical
        for (k1, v1), (k2, v2) in zip(m.state_dict().items(), loaded.state_dict().items()):
            assert torch.allclose(v1, v2)

    def test_v3_save_then_load_returns_v3(self, tmp_path):
        cfg = MCRConfig(
            vocab_size=256, d_model=64, d_state=32, num_scales=3, num_layers=2,
            scale_min=8, scale_factor=2, dropout=0.0, mlp_hidden=0, ffn_hidden=0, max_seq_len=64,
        )
        m = MCRModel(cfg)
        path = tmp_path / "v3model"
        save_model(m, str(path))
        with open(path / "config.json") as f:
            assert json.load(f)["arch_version"] == "3.0.0"
        loaded = load_model(str(path))
        assert isinstance(loaded, MCRModel)


class TestV2ToV3Conversion:
    def test_convert_produces_loadable_v3(self, tmp_path):
        m = MCRAttentionModelV2(_v2_config())
        src = tmp_path / "src"
        save_model(m, str(src))
        dst = tmp_path / "dst"
        converted = convert_v2_to_v3(str(src), str(dst), num_layers=1)
        assert isinstance(converted, MCRModel)
        # loads as V3
        loaded = load_model(str(dst))
        assert isinstance(loaded, MCRModel)
        # embedding weights transferred (identical)
        assert torch.allclose(
            m.embedding.token_embedding.weight, loaded.embedding.token_embedding.weight
        )

    def test_convert_rejects_already_v3(self, tmp_path):
        cfg = MCRConfig(
            vocab_size=256, d_model=64, d_state=32, num_scales=3, num_layers=2,
            scale_min=8, scale_factor=2, dropout=0.0, mlp_hidden=0, ffn_hidden=0, max_seq_len=64,
        )
        src = tmp_path / "v3src"
        save_model(MCRModel(cfg), str(src))
        with pytest.raises(ValueError):
            convert_v2_to_v3(str(src), str(tmp_path / "out"))
