"""Tests for the V3 MCRModel — shapes, streaming, gradients, tied embeddings."""

import pytest
import torch

from mcr_attention.config import MCRConfig
from mcr_attention.model import MCRModel


@pytest.fixture
def model_config():
    return MCRConfig(
        vocab_size=256, d_model=64, d_state=32, num_scales=3, num_layers=2,
        scale_min=8, scale_factor=2, dropout=0.0, use_input_gate=True,
        mlp_hidden=0, ffn_hidden=0, max_seq_len=128,
    )


@pytest.fixture
def model(model_config):
    m = MCRModel(model_config)
    m.eval()
    return m


class TestForwardShape:
    def test_causal_forward_shape(self, model, model_config):
        B, N = 2, 16
        ids = torch.randint(0, model_config.vocab_size, (B, N))
        assert model(ids).shape == (B, N, model_config.vocab_size)

    def test_predict_next_shape(self, model, model_config):
        B, N = 2, 16
        ids = torch.randint(0, model_config.vocab_size, (B, N))
        assert model.predict_next(ids).shape == (B, model_config.vocab_size)

    def test_forward_with_mask(self, model, model_config):
        B, N = 2, 10
        ids = torch.randint(0, model_config.vocab_size, (B, N))
        mask = torch.ones(B, N)
        mask[:, -3:] = 0
        assert model(ids, mask=mask).shape == (B, N, model_config.vocab_size)

    def test_short_sequence(self, model, model_config):
        ids = torch.randint(0, model_config.vocab_size, (2, 2))
        assert model(ids).shape == (2, 2, model_config.vocab_size)


class TestStreaming:
    def test_init_stream_states_structure(self, model, model_config):
        states = model.init_stream_states(2)
        assert len(states) == model_config.num_layers
        for s in states:
            assert s.shape == (model_config.num_scales, 2, model_config.d_state)

    def test_stream_step_shapes(self, model, model_config):
        states = model.init_stream_states(2)
        token = torch.randint(0, model_config.vocab_size, (2, 1))
        logits, new_states = model.stream_step(token, states, position=0)
        assert logits.shape == (2, model_config.vocab_size)
        assert len(new_states) == model_config.num_layers
        assert new_states[0].shape == (model_config.num_scales, 2, model_config.d_state)

    def test_multi_step_streaming(self, model, model_config):
        states = model.init_stream_states(2)
        for pos in range(10):
            token = torch.randint(0, model_config.vocab_size, (2, 1))
            logits, states = model.stream_step(token, states, position=pos)
            assert logits.shape == (2, model_config.vocab_size)


class TestLongContext:
    """V4: unbounded context via chunked state-carry forwards."""

    def test_forward_chunked_matches_forward(self, model, model_config):
        ids = torch.randint(0, model_config.vocab_size, (2, 100))
        with torch.no_grad():
            full = model(ids)
            chunked = model.forward_chunked(ids, chunk_size=37)
        assert full.shape == chunked.shape
        assert torch.allclose(full, chunked, atol=1e-3)

    def test_forward_chunked_long_sequence(self, model, model_config):
        """A sequence far beyond any scale length still produces logits."""
        ids = torch.randint(0, model_config.vocab_size, (1, 4096))
        with torch.no_grad():
            logits = model.forward_chunked(ids, chunk_size=256)
        assert logits.shape == (1, 4096, model_config.vocab_size)
        assert torch.isfinite(logits).all()

    def test_forward_chunked_with_mask(self, model, model_config):
        ids = torch.randint(0, model_config.vocab_size, (1, 60))
        mask = torch.ones(1, 60)
        mask[:, -10:] = 0
        with torch.no_grad():
            a = model(ids, mask=mask)
            b = model.forward_chunked(ids, chunk_size=23, mask=mask)
        assert torch.allclose(a, b, atol=1e-3)


class TestGradientFlow:
    def test_backward_produces_gradients(self, model_config):
        model = MCRModel(model_config)
        model.train()
        ids = torch.randint(0, model_config.vocab_size, (2, 8))
        logits = model(ids)
        target = torch.randint(0, model_config.vocab_size, (2, 8))
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, model_config.vocab_size), target[:, 1:].reshape(-1)
        )
        loss.backward()
        assert model.embedding.token_embedding.weight.grad is not None
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No gradient for {name}"

    def test_optimizer_step(self, model_config):
        model = MCRModel(model_config)
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        ids = torch.randint(0, model_config.vocab_size, (2, 8))
        logits = model(ids)
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, model_config.vocab_size), ids[:, 1:].reshape(-1)
        )
        loss.backward()
        opt.step()


class TestTiedEmbeddings:
    def test_tied_shares_weight(self):
        cfg = MCRConfig(
            vocab_size=256, d_model=64, d_state=32, num_scales=3, num_layers=2,
            scale_min=8, scale_factor=2, dropout=0.0, mlp_hidden=64,
            ffn_hidden=0, max_seq_len=64, tie_embeddings=True,
        )
        model = MCRModel(cfg)
        assert model.head.output_weight is model.embedding.token_embedding.weight

    def test_tied_forward(self):
        cfg = MCRConfig(
            vocab_size=256, d_model=64, d_state=32, num_scales=3, num_layers=2,
            scale_min=8, scale_factor=2, dropout=0.0, mlp_hidden=64,
            ffn_hidden=0, max_seq_len=64, tie_embeddings=True,
        )
        model = MCRModel(cfg).eval()
        ids = torch.randint(0, 256, (2, 8))
        assert model(ids).shape == (2, 8, 256)


class TestDepth:
    def test_more_layers_more_params(self, model_config):
        cfg1 = MCRConfig(**{**model_config.__dict__, "num_layers": 1})
        cfg4 = MCRConfig(**{**model_config.__dict__, "num_layers": 4})
        p1 = sum(p.numel() for p in MCRModel(cfg1).parameters())
        p4 = sum(p.numel() for p in MCRModel(cfg4).parameters())
        assert p4 > p1


class TestRawLogits:
    def test_logits_can_be_negative(self, model, model_config):
        ids = torch.randint(0, model_config.vocab_size, (2, 8))
        logits = model(ids)
        assert (logits < 0).any()
