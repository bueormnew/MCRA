"""Unit tests for MCRConfig (V3)."""

import pytest

from mcr_attention.config import MCRConfig, MCRAttentionConfig


class TestDefaults:
    def test_default_values(self):
        config = MCRConfig()
        assert config.vocab_size == 32000
        assert config.d_model == 512
        assert config.d_state == 128
        assert config.num_scales == 8
        assert config.num_layers == 6
        assert config.scale_min == 256
        assert config.scale_factor == 2
        assert config.dropout == 0.1
        assert config.use_input_gate is True
        assert config.use_rope is True
        assert config.init_scales_geometric is True
        assert config.ffn_type == "swiglu"
        assert config.tie_embeddings is False
        assert config.max_seq_len == 32768
        assert config.arch_version == "3.0.0"

    def test_alias_compatibility(self):
        assert MCRAttentionConfig is MCRConfig


class TestScaleLengths:
    def test_default_scale_lengths(self):
        assert MCRConfig().scale_lengths == [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]

    def test_custom_scale_lengths(self):
        assert MCRConfig(num_scales=3, scale_min=4, scale_factor=3).scale_lengths == [4, 12, 36]


class TestResolvedFfnHidden:
    def test_auto_when_zero(self):
        cfg = MCRConfig(d_model=512, ffn_hidden=0)
        assert cfg.resolved_ffn_hidden == round(8 / 3 * 512)  # 1365

    def test_explicit(self):
        cfg = MCRConfig(d_model=512, ffn_hidden=2048)
        assert cfg.resolved_ffn_hidden == 2048


class TestValidation:
    def test_invalid_vocab_size(self):
        with pytest.raises(ValueError, match="vocab_size"):
            MCRConfig(vocab_size=0)

    def test_invalid_d_model_zero(self):
        with pytest.raises(ValueError, match="d_model"):
            MCRConfig(d_model=0)

    def test_d_model_must_be_even(self):
        with pytest.raises(ValueError, match="even"):
            MCRConfig(d_model=65)

    def test_invalid_num_scales(self):
        with pytest.raises(ValueError, match="num_scales"):
            MCRConfig(num_scales=0)

    def test_invalid_num_layers(self):
        with pytest.raises(ValueError, match="num_layers"):
            MCRConfig(num_layers=0)

    def test_invalid_dropout(self):
        with pytest.raises(ValueError, match="dropout"):
            MCRConfig(dropout=1.0)

    def test_invalid_scale_factor(self):
        with pytest.raises(ValueError, match="scale_factor"):
            MCRConfig(scale_factor=1)

    def test_invalid_ffn_type(self):
        with pytest.raises(ValueError, match="ffn_type"):
            MCRConfig(ffn_type="relu")

    def test_valid_custom_config(self):
        config = MCRConfig(
            vocab_size=1000, d_model=128, d_state=64, num_scales=4, num_layers=3,
            scale_min=16, scale_factor=2, dropout=0.0, mlp_hidden=0, ffn_hidden=0,
            max_seq_len=1024,
        )
        assert config.scale_lengths == [16, 32, 64, 128]
        assert config.num_layers == 3

    def test_mlp_hidden_zero_allowed(self):
        assert MCRConfig(mlp_hidden=0).mlp_hidden == 0
