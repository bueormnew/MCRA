"""Regression tests for the V3 train/inference consistency (the V2 P1 fix).

In V3 the parallel (training) forward and the streaming (inference) step compute
*exactly the same mathematics* at each position. This file pins that invariant
so it can never silently regress.
"""

import pytest
import torch

from mcr_attention.config import MCRConfig
from mcr_attention.model import MCRModel


def _config(num_layers=2, num_scales=3, d_model=64, d_state=32):
    return MCRConfig(
        vocab_size=256, d_model=d_model, d_state=d_state, num_scales=num_scales,
        num_layers=num_layers, scale_min=8, scale_factor=2, dropout=0.0,
        use_input_gate=True, mlp_hidden=0, ffn_hidden=0, max_seq_len=256,
    )


class TestTrainInferenceConsistency:
    def test_parallel_matches_streaming_last_position(self):
        torch.manual_seed(0)
        model = MCRModel(_config()).eval()
        seq = torch.randint(0, 256, (1, 32))

        log_parallel = model(seq)[:, -1, :].squeeze(0)

        states = model.init_stream_states(1)
        log_stream = None
        for pos in range(32):
            log_stream, states = model.stream_step(seq[:, pos:pos + 1], states, pos)
        log_stream = log_stream.squeeze(0)

        assert torch.allclose(log_parallel, log_stream, atol=1e-4), (
            f"max diff {(log_parallel - log_stream).abs().max():.2e}"
        )
        assert int(log_parallel.argmax()) == int(log_stream.argmax())

    def test_consistency_holds_for_deep_model(self):
        torch.manual_seed(1)
        model = MCRModel(_config(num_layers=4)).eval()
        seq = torch.randint(0, 256, (1, 24))
        log_parallel = model(seq)[:, -1, :].squeeze(0)
        states = model.init_stream_states(1)
        log_stream = None
        for pos in range(24):
            log_stream, states = model.stream_step(seq[:, pos:pos + 1], states, pos)
        assert torch.allclose(log_parallel, log_stream.squeeze(0), atol=1e-4)

    def test_consistency_holds_for_long_memory_scales(self):
        """The V2 bug surfaced for weak-decay (long-memory) scales. Verify V3
        stays consistent even when decays are weak."""
        torch.manual_seed(2)
        cfg = _config(num_scales=4)
        model = MCRModel(cfg).eval()
        with torch.no_grad():
            for blk in model.blocks:
                for sc in blk.memory.scales:
                    sc.lambda_param.fill_(-10.0)  # near-perfect memory
        seq = torch.randint(0, 256, (1, 40))
        log_parallel = model(seq)[:, -1, :].squeeze(0)
        states = model.init_stream_states(1)
        log_stream = None
        for pos in range(40):
            log_stream, states = model.stream_step(seq[:, pos:pos + 1], states, pos)
        cos = torch.nn.functional.cosine_similarity(log_parallel, log_stream.squeeze(0), dim=0)
        assert cos > 0.999, f"cosine {cos:.4f} — train/inference diverged"
