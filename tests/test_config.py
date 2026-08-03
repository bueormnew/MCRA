"""Unit tests for MCRAttentionConfig."""

import pytest

from mcr_attention.config import MCRAttentionConfig


class TestMCRAttentionConfigDefaults:
    """Test default configuration values."""

    def test_default_values(self):
        config = MCRAttentionConfig()
        assert config.vocab_size == 32000
        assert config.d_model == 512
        assert config.d_state == 128
        assert config.num_scales == 8
        assert config.scale_min == 256
        assert config.scale_factor == 2
        assert config.rope_base == 10000.0
        assert config.dropout == 0.1
        assert config.use_input_gate is True
        assert config.tie_embeddings is False
        assert config.mlp_hidden == 2048
        assert config.max_seq_len == 32768


class TestScaleLengths:
    """Test scale_lengths property."""

    def test_default_scale_lengths(self):
        config = MCRAttentionConfig()
        lengths = config.scale_lengths
        assert len(lengths) == 8
        # L_k = 256 * 2^(k-1) for k=1..8
        expected = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
        assert lengths == expected

    def test_custom_scale_lengths(self):
        config = MCRAttentionConfig(num_scales=3, scale_min=4, scale_factor=3)
        lengths = config.scale_lengths
        assert lengths == [4, 12, 36]

    def test_single_scale(self):
        config = MCRAttentionConfig(num_scales=1, scale_min=100, scale_factor=2)
        assert config.scale_lengths == [100]


class TestValidation:
    """Test __post_init__ validation."""

    def test_invalid_vocab_size_zero(self):
        with pytest.raises(ValueError, match="vocab_size"):
            MCRAttentionConfig(vocab_size=0)

    def test_invalid_vocab_size_negative(self):
        with pytest.raises(ValueError, match="vocab_size"):
            MCRAttentionConfig(vocab_size=-1)

    def test_invalid_d_model_zero(self):
        with pytest.raises(ValueError, match="d_model"):
            MCRAttentionConfig(d_model=0)

    def test_invalid_d_model_negative(self):
        with pytest.raises(ValueError, match="d_model"):
            MCRAttentionConfig(d_model=-5)

    def test_invalid_d_state_zero(self):
        with pytest.raises(ValueError, match="d_state"):
            MCRAttentionConfig(d_state=0)

    def test_invalid_d_state_negative(self):
        with pytest.raises(ValueError, match="d_state"):
            MCRAttentionConfig(d_state=-1)

    def test_invalid_num_scales_zero(self):
        with pytest.raises(ValueError, match="num_scales"):
            MCRAttentionConfig(num_scales=0)

    def test_invalid_num_scales_negative(self):
        with pytest.raises(ValueError, match="num_scales"):
            MCRAttentionConfig(num_scales=-2)

    def test_invalid_dropout_negative(self):
        with pytest.raises(ValueError, match="dropout"):
            MCRAttentionConfig(dropout=-0.1)

    def test_invalid_dropout_one(self):
        with pytest.raises(ValueError, match="dropout"):
            MCRAttentionConfig(dropout=1.0)

    def test_invalid_dropout_above_one(self):
        with pytest.raises(ValueError, match="dropout"):
            MCRAttentionConfig(dropout=1.5)

    def test_valid_dropout_zero(self):
        config = MCRAttentionConfig(dropout=0.0)
        assert config.dropout == 0.0

    def test_valid_dropout_just_below_one(self):
        config = MCRAttentionConfig(dropout=0.99)
        assert config.dropout == 0.99

    def test_invalid_scale_factor_one(self):
        with pytest.raises(ValueError, match="scale_factor"):
            MCRAttentionConfig(scale_factor=1)

    def test_invalid_scale_min_zero(self):
        with pytest.raises(ValueError, match="scale_min"):
            MCRAttentionConfig(scale_min=0)

    def test_valid_config_custom(self):
        """Verify a fully custom valid config doesn't raise."""
        config = MCRAttentionConfig(
            vocab_size=1000,
            d_model=128,
            d_state=64,
            num_scales=4,
            scale_min=16,
            scale_factor=2,
            rope_base=5000.0,
            dropout=0.0,
            use_input_gate=False,
            tie_embeddings=True,
            mlp_hidden=512,
            max_seq_len=1024,
        )
        assert config.vocab_size == 1000
        assert config.scale_lengths == [16, 32, 64, 128]
