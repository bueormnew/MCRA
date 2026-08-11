"""HuggingFace integration tests for MCR-Attention V4.

The model sizes are **parameters**, not fixed defaults: parametrize the
fixture with any ``MCRPretrainedConfig``-compatible dict.

Skipped automatically when ``transformers`` is not installed
(``pip install mcr-attention[hf]``).
"""

import pytest

torch = pytest.importorskip("torch")
hf = pytest.importorskip("mcr_attention.hf")
transformers = pytest.importorskip("transformers")

from mcr_attention.hf import MCRForCausalLM, MCRPretrainedConfig, MCRCache
from mcr_attention.api import generate as native_generate, GenerationConfig

# Model sizes as parameters (any config works — nothing hardcoded).
CONFIGS = [
    dict(vocab_size=64, d_model=32, d_state=16, num_scales=2, num_layers=1,
         scale_min=8, scale_factor=2, dropout=0.0, mlp_hidden=0, ffn_hidden=0,
         max_seq_len=64),
    dict(vocab_size=96, d_model=48, d_state=24, num_scales=3, num_layers=2,
         scale_min=8, scale_factor=2, dropout=0.0, mlp_hidden=48, ffn_hidden=0,
         max_seq_len=64),
]


@pytest.fixture(params=CONFIGS)
def hf_model(request):
    return MCRForCausalLM(MCRPretrainedConfig(**request.param)).eval()


class TestForward:
    def test_forward_shapes(self, hf_model):
        cfg = hf_model.config
        ids = torch.randint(1, cfg.vocab_size, (2, 12))
        out = hf_model(input_ids=ids)
        assert out.logits.shape == (2, 12, cfg.vocab_size)
        assert out.get("loss") is None

    def test_forward_with_labels_loss(self, hf_model):
        cfg = hf_model.config
        ids = torch.randint(1, cfg.vocab_size, (2, 12))
        out = hf_model(input_ids=ids, labels=ids)
        assert out.loss is not None
        assert torch.isfinite(out.loss)
        assert out.loss.ndim == 0

    def test_config_roundtrip(self, hf_model):
        cfg = hf_model.config
        mcr = cfg.to_mcr_config()
        back = MCRPretrainedConfig.from_mcr_config(mcr)
        assert back.to_mcr_config() == mcr


class TestStreamingCache:
    def test_prefill_returns_cache(self, hf_model):
        ids = torch.randint(1, hf_model.config.vocab_size, (1, 16))
        out = hf_model(input_ids=ids, past_key_values=None, use_cache=True)
        assert isinstance(out.past_key_values, MCRCache)
        assert out.past_key_values.get_seq_length() == 16
        assert len(out.past_key_values.states) == hf_model.config.num_layers

    def test_cache_step_matches_native_stream(self, hf_model):
        cfg = hf_model.config
        ids = torch.randint(1, cfg.vocab_size, (1, 10))
        with torch.no_grad():
            # Native streaming reference: 10 steps, then one more at position 10.
            states = hf_model.model.init_stream_states(1)
            for p in range(10):
                _, states = hf_model.model.stream_step(ids[:, p:p + 1], states, p)
            log_ref, _ = hf_model.model.stream_step(ids[:, -1:], states, 10)
            # HF path with cache: prefill then one step.
            out = hf_model(input_ids=ids, past_key_values=None, use_cache=True)
            out2 = hf_model(
                input_ids=ids[:, -1:],
                past_key_values=out.past_key_values,
                use_cache=True,
            )
            assert out2.past_key_values.get_seq_length() == 11
            assert torch.allclose(out2.logits[:, 0], log_ref, atol=1e-5)

    def test_generate_matches_native_greedy(self, hf_model):
        cfg = hf_model.config
        prompt = torch.randint(1, cfg.vocab_size, (1, 8))
        with torch.no_grad():
            hf_out = hf_model.generate(prompt, max_new_tokens=12, do_sample=False)
            native = native_generate(
                hf_model.model,
                prompt=prompt[0].tolist(),
                config=GenerationConfig(max_tokens=12, temperature=0.0),
            )
        assert torch.equal(hf_out[0, 8:], torch.tensor(native))


class TestSaveLoad:
    def test_save_pretrained_own_roundtrip(self, hf_model, tmp_path):
        path = tmp_path / "mcr"
        hf_model.save_pretrained(str(path))
        loaded = MCRForCausalLM.from_pretrained(str(path))
        ids = torch.randint(1, hf_model.config.vocab_size, (1, 8))
        with torch.no_grad():
            a = hf_model(input_ids=ids).logits
            b = loaded(input_ids=ids).logits
        assert torch.allclose(a, b, atol=1e-5)

    def test_auto_model_for_causal_lm_roundtrip(self, hf_model, tmp_path):
        from transformers import AutoModelForCausalLM

        path = tmp_path / "mcr_auto"
        hf_model.save_pretrained(str(path))
        auto = AutoModelForCausalLM.from_pretrained(str(path), trust_remote_code=True)
        # Remote-code loading may import the class under a distinct module
        # object, so check behavior + class name instead of identity.
        assert type(auto).__name__ == "MCRForCausalLM"
        prompt = torch.randint(1, hf_model.config.vocab_size, (1, 6))
        out = auto.generate(prompt, max_new_tokens=6, do_sample=False)
        assert out.shape == (1, 12)

    def test_auto_config_roundtrip(self, hf_model, tmp_path):
        from transformers import AutoConfig

        path = tmp_path / "mcr_cfg"
        hf_model.config.save_pretrained(str(path))
        cfg = AutoConfig.from_pretrained(str(path), trust_remote_code=True)
        assert cfg.model_type == "mcr"
        assert cfg.num_layers == hf_model.config.num_layers
        assert cfg.d_model == hf_model.config.d_model


class TestGenerateText:
    def test_requires_tokenizer(self, hf_model):
        with pytest.raises(RuntimeError):
            hf_model.generate_text("hola", max_new_tokens=4)
