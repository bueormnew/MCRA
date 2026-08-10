# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Scan implementations for MCR-Attention linear recurrences.

Implements the linear recurrence ``h_t = a_t * h_{t-1} + b_t`` (``h_0 = 0``)
with ``a_t = exp(log_a_t)``.

Three implementations are provided:

* :func:`sequential_scan` — for-loop reference (ground truth for tests).
* :func:`associative_scan` — stable parallel prefix scan (iterative doubling),
  O(N log N) work but numerically robust in any regime. This is the fallback.
* :func:`fast_linear_scan` — O(N) analytic scan using ``cumsum`` computed in
  float64 for numerical stability; falls back to :func:`associative_scan`
  only when the dynamic range would overflow even float64 (essentially never
  for realistic configs). Supports chunked execution to bound peak memory.

The recurrence has the closed-form solution::

    log_A_t = cumsum(log_a)              # cumulative log-decay
    h_t     = exp(log_A_t) * cumsum(b * exp(-log_A_t))

which is a single fused :func:`~torch.cumsum` per channel — true O(N) work.
Chunked mode splits the sequence into ``chunk_size`` blocks and carries the
hidden state across chunks (``h_true = exp(log_A_chunk)*carry + h_zero``),
reducing peak memory from O(N) to O(chunk_size) — critical for T4 / long
contexts (e.g. 2048 tokens) with many scales.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# float64 can represent exp() up to ~709; leave generous headroom.
_FLOAT64_LOG_LIMIT = 700.0
_DEFAULT_CHUNK_SIZE = 512


def sequential_scan(
    log_decays: torch.Tensor,
    inputs: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sequential (for-loop) reference implementation of the linear recurrence.

    Computes ``h_t = a_t * h_(t-1) + b_t`` for each position, where
    ``a_t = exp(log_decays[:, t, :])``. For masked positions (``mask=0``) the
    hidden state is preserved unchanged: ``h_t = h_(t-1)``.

    Args:
        log_decays: ``[B, L, D]`` log-decay values (``<= 0`` since ``a in (0, 1]``).
        inputs: ``[B, L, D]`` input values (``B^(k) @ e_t``).
        mask: ``[B, L]`` optional binary mask (1=valid, 0=padding).

    Returns:
        ``[B, L, D]`` all hidden states ``h_1 .. h_L``.
    """
    B, L, D = inputs.shape
    hiddens = torch.zeros_like(inputs)
    h = torch.zeros(B, D, device=inputs.device, dtype=inputs.dtype)

    for t in range(L):
        a_t = torch.exp(log_decays[:, t, :])
        b_t = inputs[:, t, :]
        h_new = a_t * h + b_t
        if mask is not None:
            m_t = mask[:, t].unsqueeze(-1)
            h = m_t * h_new + (1.0 - m_t) * h
        else:
            h = h_new
        hiddens[:, t, :] = h

    return hiddens


def associative_scan(
    log_decays: torch.Tensor,
    inputs: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Stable parallel prefix scan (iterative doubling).

    Uses the associative operator
    ``(A_2, b_2) o (A_1, b_1) = (A_2 * A_1, A_2 * b_1 + b_2)`` in log-space.
    O(N log N) work, O(log N) parallel depth, numerically robust in every
    regime (no overflow). Used as the correctness fallback for
    :func:`fast_linear_scan`.

    Args:
        log_decays: ``[B, L, D]`` log-decay values (``<= 0``).
        inputs: ``[B, L, D]`` input values.
        mask: ``[B, L]`` optional binary mask.

    Returns:
        ``[B, L, D]`` all hidden states.
    """
    B, L, D = inputs.shape

    if mask is not None:
        m = mask.unsqueeze(-1)
        log_decays = log_decays * m  # log(1)=0 where masked => identity
        inputs = inputs * m  # b_t=0 where masked

    log_a = log_decays.clone()
    h = inputs.clone()

    stride = 1
    while stride < L:
        shifted_log_a = F.pad(log_a[:, :-stride, :], (0, 0, stride, 0))
        shifted_h = F.pad(h[:, :-stride, :], (0, 0, stride, 0))
        log_a_new = log_a + shifted_log_a
        h_new = torch.exp(log_a) * shifted_h + h

        update_mask = torch.zeros(L, device=inputs.device, dtype=inputs.dtype)
        update_mask[stride:] = 1.0
        update_mask = update_mask.unsqueeze(0).unsqueeze(-1)

        log_a = torch.where(update_mask.bool(), log_a_new, log_a)
        h = torch.where(update_mask.bool(), h_new, h)
        stride *= 2

    return h


def fast_linear_scan(
    log_decays: torch.Tensor,
    inputs: torch.Tensor,
    mask: torch.Tensor | None = None,
    chunk_size: int | None = _DEFAULT_CHUNK_SIZE,
) -> torch.Tensor:
    """O(N) analytic scan via a single fused cumsum.

    Implements ``h_t = exp(log_A_t) * cumsum(b * exp(-log_A_t))`` with
    ``log_A_t = cumsum(log_a)``. Computed in float64 for numerical stability;
    falls back to the stable :func:`associative_scan` only when the cumulative
    log-decay range would overflow even float64 (``|log_A| > 700``), which does
    not occur for realistic decays and sequence lengths.

    Chunked mode: when ``L > chunk_size`` the sequence is processed in
    ``chunk_size`` blocks with carry propagation (``O(chunk_size)`` peak memory
    instead of ``O(L)``). This is essential for long sequences (e.g. 2048)
    on T4 GPUs with ``d_state=128`` and 8 scales (otherwise the temporary
    float64 buffers would OOM).

    Args:
        log_decays: ``[B, L, D]`` log-decay values (``<= 0``).
        inputs: ``[B, L, D]`` input values.
        mask: ``[B, L]`` optional binary mask.
        chunk_size: Split ``L`` into chunks of this size. ``None`` or ``0``
            disables chunking (single pass). Default 512 is a good balance for
            T4 (14 GB) — 4 chunks for L=2048.

    Returns:
        ``[B, L, D]`` all hidden states.
    """
    # Normalize mask early — multiply once, then treat as mask=None (saves a
    # branch inside the hot loop and makes chunked carry trivially correct).
    if mask is not None:
        m = mask.unsqueeze(-1)
        # Use float multiply to keep dtype; masked positions: log=0 (a=1), b=0.
        log_decays = log_decays * m
        inputs = inputs * m
        mask = None  # already fused

    B, L, D = inputs.shape

    # Decide chunking
    if chunk_size is None or chunk_size <= 0:
        chunk_size = L
    use_chunked = L > chunk_size

    # Fast overflow guard — if total cum would overflow float64, fall back to
    # the stable doubling scan (pathological strong decays, virtually never hit
    # with geometric init).
    cum_lower = log_decays.detach().sum(dim=1).min().item()
    if cum_lower < -_FLOAT64_LOG_LIMIT:
        return associative_scan(log_decays, inputs, None)

    orig_dtype = inputs.dtype
    device = inputs.device

    if not use_chunked:
        # Single-pass fast path (original, but with early-mask fusion)
        log_a = log_decays.double()
        b = inputs.double()

        log_A = torch.cumsum(log_a, dim=1)  # [B, L, D]
        log_A = log_A.clamp(min=-_FLOAT64_LOG_LIMIT, max=0.0)
        inv = torch.exp(-log_A)  # [B, L, D]
        acc = torch.cumsum(b * inv, dim=1)  # [B, L, D]
        h = torch.exp(log_A) * acc  # [B, L, D]
        return h.to(orig_dtype)

    # Chunked fast path — O(chunk_size) peak memory
    h_out = torch.empty_like(inputs)
    h_carry = torch.zeros(B, D, device=device, dtype=torch.float64)

    for start in range(0, L, chunk_size):
        end = min(start + chunk_size, L)
        log_a_chunk = log_decays[:, start:end, :].double()
        b_chunk = inputs[:, start:end, :].double()

        # Per-chunk stable check: if this chunk alone would overflow, fall back
        # to associative for the chunk (still with carry). In practice this
        # branch is never taken for geometric decays.
        chunk_cum = log_a_chunk.sum(dim=1).min().item()
        # If chunk would overflow, use associative for this chunk
        if chunk_cum < -_FLOAT64_LOG_LIMIT:
            # associative per chunk starting from zero, then propagate carry
            h_zero = associative_scan(log_a_chunk.float(), b_chunk.float(), None).double()
            # Need exp(log_A_chunk) for carry term — approximate via carry factor
            # For overflow case we fall back to sequential carry via loop (slow but safe)
            # Use sequential scan for carry propagation stepwise
            # Simpler: run sequential_scan for the chunk with carry
            # Compute chunk sequentially with carry
            # We'll just run sequential logic per position for this chunk
            C = end - start
            h_chunk = torch.empty_like(h_zero)
            h = h_carry.clone()
            for t in range(C):
                a_t = torch.exp(log_a_chunk[:, t, :])
                b_t = b_chunk[:, t, :]
                h = a_t * h + b_t
                h_chunk[:, t, :] = h
            h_true = h_chunk
        else:
            log_A_chunk = torch.cumsum(log_a_chunk, dim=1)
            log_A_chunk = log_A_chunk.clamp(min=-_FLOAT64_LOG_LIMIT, max=0.0)
            exp_neg = torch.exp(-log_A_chunk)
            acc_chunk = torch.cumsum(b_chunk * exp_neg, dim=1)
            exp_pos = torch.exp(log_A_chunk)
            h_zero = exp_pos * acc_chunk
            # Propagate carry: h_true = h_zero + exp_pos * carry
            h_true = h_zero + exp_pos * h_carry.unsqueeze(1)

        h_out[:, start:end, :] = h_true.to(orig_dtype)
        h_carry = h_true[:, -1, :].double()

        # Help GC between chunks — especially important under autocast fp16 where
        # temporaries are many.
        del log_a_chunk, b_chunk, h_zero, h_true
        # exp_* may not exist in overflow branch
        # torch.cuda.empty_cache not needed every chunk

    return h_out


def parallel_scan(
    log_decays: torch.Tensor,
    inputs: torch.Tensor,
    mask: torch.Tensor | None = None,
    chunk_size: int | None = _DEFAULT_CHUNK_SIZE,
) -> torch.Tensor:
    """Default scan used by the model: fast O(N) analytic scan.

    Equivalent to :func:`fast_linear_scan`; kept as the canonical entry point
    so callers do not need to know about the implementation/fallback details.

    Args:
        log_decays: ``[B, L, D]`` log-decay values.
        inputs: ``[B, L, D]`` input values.
        mask: Optional binary mask.
        chunk_size: Forwarded to :func:`fast_linear_scan`. ``None`` disables
            chunking.
    """
    return fast_linear_scan(log_decays, inputs, mask, chunk_size=chunk_size)
