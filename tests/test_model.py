"""Tests for MCRAttentionModel — forward shapes, streaming, gradient flow."""

import pytest
import torch

from mcr_attention.config import MCRAttentionConfig
from mcr_attention.model import MCRAttentionModel


@pytest.fixture
def model_config():
    """Small config for fast model tests."""
    return MCRAttentionConfig(
        vocab_size=256,
        d_model=64,
        d_state=32,
        num_scales=3,
        scale_min=4,
        scale_factor=2,
        dropout=0.0,
        use_input_gate=True,
        mlp_hidden=128,
        max_seq_len=64,
    )


@pytest.fixture
def model(model_config):
    """Instantiate model in eval mode for deterministic tests."""
    m = MCRAttentionModel(model_config)
    m.eval()
    return m


class TestForwardShape:
    """Test that offline forward produces correct output shapes."""

    def test_basic_forward_shape(self, model, model_config):
        B, N = 2, 16
        token_ids = torch.randint(0, model_config.vocab_size, (B, N))
        logits = model(token_ids)
        assert logits.shape == (B, model_config.vocab_size)

    def test_single_token_forward(self, model, model_config):
        B, N = 1, 1
        token_ids = torch.randint(0, model_config.vocab_size, (B, N))
        logits = model(token_ids)
        assert logits.shape == (B, model_config.vocab_size)

    def test_forward_with_mask(self, model, model_config):
        B, N = 2, 10
        token_ids = torch.randint(0, model_config.vocab_size, (B, N))
        mask = torch.ones(B, N)
        mask[:, -3:] = 0  # Mask last 3 positions
        logits = model(token_ids, mask=mask)
        assert logits.shape == (B, model_config.vocab_size)

    def test_sequence_shorter_than_all_scales(self, model, model_config):
        """When input is shorter than the smallest scale window, model still works."""
        B, N = 2, 2  # scale_min=4, so N < L_1
        token_ids = torch.randint(0, model_config.vocab_size, (B, N))
        logits = model(token_ids)
        assert logits.shape == (B, model_config.vocab_size)

    def test_batch_size_independence(self, model, model_config):
        """Different batch sizes should work."""
        N = 8
        for B in [1, 4, 8]:
            token_ids = torch.randint(0, model_config.vocab_size, (B, N))
            logits = model(token_ids)
            assert logits.shape == (B, model_config.vocab_size)


class TestStreaming:
    """Test streaming mode (stream_step + init_stream_states)."""

    def test_init_stream_states_shape(self, model, model_config):
        B = 2
        states = model.init_stream_states(B)
        assert len(states) == model_config.num_scales
        for s in states:
            assert s.shape == (B, model_config.d_state)

    def test_stream_step_shapes(self, model, model_config):
        B = 2
        states = model.init_stream_states(B)
        token_id = torch.randint(0, model_config.vocab_size, (B, 1))
        logits, new_states = model.stream_step(token_id, states, position=0)
        assert logits.shape == (B, model_config.vocab_size)
        assert len(new_states) == model_config.num_scales
        for s in new_states:
            assert s.shape == (B, model_config.d_state)

    def test_multi_step_streaming(self, model, model_config):
        """Run multiple streaming steps sequentially."""
        B = 2
        states = model.init_stream_states(B)
        for pos in range(10):
            token_id = torch.randint(0, model_config.vocab_size, (B, 1))
            logits, states = model.stream_step(token_id, states, position=pos)
            assert logits.shape == (B, model_config.vocab_size)

    def test_states_change_over_steps(self, model, model_config):
        """States should evolve as tokens are processed."""
        B = 1
        states = model.init_stream_states(B)
        token_id = torch.randint(0, model_config.vocab_size, (B, 1))
        _, new_states = model.stream_step(token_id, states, position=0)
        # At least one state tensor should differ from zeros
        any_changed = any(
            not torch.allclose(s, torch.zeros_like(s)) for s in new_states
        )
        assert any_changed, "States should change after processing a token"


class TestGradientFlow:
    """Test that gradients propagate through the full model."""

    def test_backward_produces_gradients(self, model_config):
        model = MCRAttentionModel(model_config)
        model.train()

        B, N = 2, 8
        token_ids = torch.randint(0, model_config.vocab_size, (B, N))
        logits = model(token_ids)

        # Simulate cross-entropy loss
        target = torch.randint(0, model_config.vocab_size, (B,))
        loss = torch.nn.functional.cross_entropy(logits, target)
        loss.backward()

        # Check gradients exist on key parameters
        assert model.embedding.token_embedding.weight.grad is not None
        assert model.router.W_q.weight.grad is not None
        assert model.head.hidden.weight.grad is not None

    def test_all_parameters_receive_gradients(self, model_config):
        model = MCRAttentionModel(model_config)
        model.train()

        B, N = 2, 8
        token_ids = torch.randint(0, model_config.vocab_size, (B, N))
        logits = model(token_ids)

        target = torch.randint(0, model_config.vocab_size, (B,))
        loss = torch.nn.functional.cross_entropy(logits, target)
        loss.backward()

        # All learnable parameters should have gradients
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_optimizer_step(self, model_config):
        """Test that a standard optimizer can update all parameters."""
        model = MCRAttentionModel(model_config)
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        B, N = 2, 8
        token_ids = torch.randint(0, model_config.vocab_size, (B, N))
        logits = model(token_ids)

        target = torch.randint(0, model_config.vocab_size, (B,))
        loss = torch.nn.functional.cross_entropy(logits, target)
        loss.backward()
        optimizer.step()

        # No error means success — optimizer updated all params


class TestWeightInitialization:
    """Test weight initialization patterns."""

    def test_embedding_initialized_normal(self, model, model_config):
        """Embedding weights should be ~normal(0, 0.02)."""
        weight = model.embedding.token_embedding.weight.data
        # Check that std is roughly 0.02 (within tolerance for finite samples)
        assert weight.std().item() < 0.05, "Embedding std too large"
        assert abs(weight.mean().item()) < 0.01, "Embedding mean not ~0"

    def test_linear_bias_zeros(self, model):
        """All Linear biases should be initialized to zero."""
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear) and module.bias is not None:
                assert torch.allclose(
                    module.bias.data, torch.zeros_like(module.bias.data)
                ), f"Bias not zero for {name}"


class TestTiedEmbeddings:
    """Test model with tied embedding weights."""

    def test_tied_embeddings_share_weight(self):
        config = MCRAttentionConfig(
            vocab_size=256,
            d_model=64,
            d_state=32,
            num_scales=3,
            scale_min=4,
            scale_factor=2,
            dropout=0.0,
            use_input_gate=True,
            mlp_hidden=64,  # Must equal d_model for tying
            max_seq_len=64,
            tie_embeddings=True,
        )
        model = MCRAttentionModel(config)
        # The head's output weight should be the same tensor as the embedding weight
        assert model.head.output_weight is model.embedding.token_embedding.weight

    def test_tied_model_forward(self):
        config = MCRAttentionConfig(
            vocab_size=256,
            d_model=64,
            d_state=32,
            num_scales=3,
            scale_min=4,
            scale_factor=2,
            dropout=0.0,
            use_input_gate=True,
            mlp_hidden=64,
            max_seq_len=64,
            tie_embeddings=True,
        )
        model = MCRAttentionModel(config)
        model.eval()
        B, N = 2, 8
        token_ids = torch.randint(0, config.vocab_size, (B, N))
        logits = model(token_ids)
        assert logits.shape == (B, config.vocab_size)


class TestRawLogits:
    """Test that output logits are raw (no softmax)."""

    def test_logits_not_normalized(self, model, model_config):
        """Logits should not sum to 1 (i.e., no softmax applied)."""
        B, N = 2, 8
        token_ids = torch.randint(0, model_config.vocab_size, (B, N))
        logits = model(token_ids)
        # Raw logits generally don't sum to 1
        sums = logits.sum(dim=-1)
        # It's astronomically unlikely all sums are exactly 1.0
        assert not torch.allclose(
            sums, torch.ones_like(sums), atol=1e-3
        ), "Logits appear to be softmax-normalized"

    def test_logits_can_be_negative(self, model, model_config):
        """Raw logits should have negative values."""
        B, N = 2, 16
        token_ids = torch.randint(0, model_config.vocab_size, (B, N))
        logits = model(token_ids)
        assert (logits < 0).any(), "Raw logits should contain negative values"
