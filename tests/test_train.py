"""End-to-end tests: Trainer (multi-position CE), generation, finetune."""

import torch
import pytest

from mcr_attention.config import MCRConfig
from mcr_attention.api import (
    create_model, Trainer, TrainingConfig, GenerationConfig, generate, save_model, load_model,
)


def _small_model():
    cfg = MCRConfig(
        vocab_size=64, d_model=32, d_state=16, num_scales=3, num_layers=2,
        scale_min=4, scale_factor=2, dropout=0.0, mlp_hidden=0, ffn_hidden=0, max_seq_len=128,
    )
    return create_model(cfg)


class TestTrainer:
    def test_fit_auto_shift_targets(self):
        model = _small_model()
        cfg = TrainingConfig(num_steps=4, warmup_steps=1, log_interval=2,
                             save_interval=0, device="cpu", lr_schedule="constant")

        def data_fn():
            return torch.randint(0, 64, (4, 16))

        stats = Trainer(model, cfg).fit(data_fn)
        assert stats["total_steps"] == 4
        assert stats["final_loss"] > 0

    def test_fit_explicit_targets_2d(self):
        model = _small_model()
        cfg = TrainingConfig(num_steps=3, warmup_steps=1, log_interval=2,
                             save_interval=0, device="cpu", lr_schedule="constant")

        def data_fn():
            ids = torch.randint(0, 64, (4, 16))
            return ids, ids  # targets = input, trainer shifts internally

        stats = Trainer(model, cfg).fit(data_fn)
        assert stats["total_steps"] == 3

    def test_fit_reduces_loss_on_copyable_task(self):
        """Multi-position training should reduce loss on a simple repeat task."""
        torch.manual_seed(0)
        model = _small_model()
        cfg = TrainingConfig(
            num_steps=60, warmup_steps=5, learning_rate=3e-3, log_interval=1000,
            save_interval=0, device="cpu", lr_schedule="constant",
        )
        # Target = previous token (predict the token you just saw) -> learnable
        base = torch.randint(0, 64, (8, 17))

        def data_fn():
            nonlocal base
            return base[:, :-1]

        stats = Trainer(model, cfg).fit(data_fn)
        assert stats["final_loss"] < 4.0  # well below uniform ln(64)=4.16

    def test_cosine_and_constant_schedule(self):
        for sched in ("cosine", "constant"):
            model = _small_model()
            cfg = TrainingConfig(num_steps=3, warmup_steps=1, log_interval=1000,
                                 save_interval=0, device="cpu", lr_schedule=sched)
            Trainer(model, cfg).fit(lambda: torch.randint(0, 64, (2, 8)))


class TestGeneration:
    def test_generate_returns_correct_count(self):
        model = _small_model()
        out = generate(model, prompt=[1, 2, 3], config=GenerationConfig(max_tokens=5, seed=0))
        assert len(out) == 5
        assert all(0 <= t < 64 for t in out)

    def test_generate_greedy_deterministic(self):
        model = _small_model()
        a = generate(model, prompt=[1, 2, 3], config=GenerationConfig(max_tokens=4, temperature=0.0))
        b = generate(model, prompt=[1, 2, 3], config=GenerationConfig(max_tokens=4, temperature=0.0))
        assert a == b

    def test_generate_empty_prompt(self):
        model = _small_model()
        out = generate(model, prompt=[], config=GenerationConfig(max_tokens=3, seed=1))
        assert len(out) == 3


class TestSaveLoadRoundtrip:
    def test_roundtrip_preserves_outputs(self, tmp_path):
        model = _small_model().eval()
        path = tmp_path / "rt"
        save_model(model, str(path))
        loaded = load_model(str(path), device="cpu").eval()
        ids = torch.randint(0, 64, (1, 8))
        with torch.no_grad():
            assert torch.allclose(model(ids), loaded(ids), atol=1e-6)
