# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Scan implementations for MCR-Attention linear recurrences.

Implements the linear recurrence ``h_t = a_t * h_{t-1} + b_t`` (``h_0 = 0``)
with ``a_t = exp(log_a_t)``.

Four implementations are provided:

* :func:`sequential_scan` — for-loop reference (ground truth for tests).
* :func:`associative_scan` — stable parallel prefix scan (iterative doubling),
  O(N log N) work but numerically robust in any regime.
* :func:`fast_linear_scan` — O(N) analytic scan using ``cumsum`` computed in
  float64 for numerical stability (kept for comparison / V3-equivalent mode).
* :func:`chunked_scan` — **the V4 workhorse**: a hierarchical chunked scan.
  The sequence is split into chunks; each chunk is scanned locally from a zero
  state (parallel, robust), a tiny scan over the chunk carries propagates the
  true start states, and every position is corrected in parallel. It is O(N)
  work, runs in float32 (no float64 penalty, no overflow for strong decays)
  and supports an explicit ``initial_state`` so arbitrarily long contexts can
  be processed chunk-by-chunk with bounded memory.

The recurrence has the closed-form solution::

    log_A_t = cumsum(log_a)              # cumulative log-decay
    h_t     = exp(log_A_t) * cumsum(b * exp(-log_A_t))

which is a single fused :func:`~torch.cumsum` per channel — true O(N) work.
:func:`chunked_scan` achieves the same complexity while staying numerically
robust and fast in float32.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# float64 can represent exp() up to ~709; leave generous headroom.
_FLOAT64_LOG_LIMIT = 700.0

# Above this log-decay range inside a scan segment, the fast shifted-prefix
# closed form would overflow an intermediate; use the doubling scan instead.
_FP32_SAFE_RANGE = 40.0


def _local_scan(log_decays: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Scan of ``[R, C, D]`` segments from a zero state (no carry).

    Fast path (shifted-prefix closed form, O(C) passes, fp32) when the
    log-decay range per row is small; robust doubling scan otherwise. Both
    compute the same recurrence; results agree up to fp32 rounding.
    """
    R, C, D = inputs.shape
    P = torch.cumsum(log_decays, dim=1)  # prefix log-decay (<= 0)
    Pmax = P.max(dim=1, keepdim=True).values
    Pmin = P.min(dim=1, keepdim=True).values
    # Rows whose prefix spans a huge log-decay range risk intermediate
    # overflow/underflow in the closed form; route them to the doubling scan.
    safe = ((Pmax - Pmin) <= _FP32_SAFE_RANGE).all(dim=-1)  # [R]
    if bool(safe.all().item()):
        # h_j = exp(P_j) * cumsum(b_i * exp(-P_i)) — with Pmax=0 shift, both
        # factors are bounded by 1 when the range is small... use Pmin shift:
        return torch.exp(P - Pmin) * torch.cumsum(inputs * torch.exp(Pmin - P), dim=1)
    if not bool(safe.any().item()):
        return associative_scan(log_decays, inputs, mask=None)
    fast = torch.exp(P - Pmin) * torch.cumsum(inputs * torch.exp(Pmin - P), dim=1)
    robust = associative_scan(log_decays, inputs, mask=None)
    return torch.where(safe.view(R, 1, 1), fast, robust)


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
    initial_state: torch.Tensor | None = None,
) -> torch.Tensor:
    """O(N) analytic scan via a single fused cumsum.

    Implements ``h_t = exp(log_A_t) * cumsum(b * exp(-log_A_t))`` with
    ``log_A_t = cumsum(log_a)``. Computed in float64 for numerical stability;
    falls back to the stable :func:`associative_scan` only when the cumulative
    log-decay range would overflow even float64 (``|log_A| > 700``), which does
    not occur for realistic decays and sequence lengths.

    Args:
        log_decays: ``[B, L, D]`` log-decay values (``<= 0``).
        inputs: ``[B, L, D]`` input values.
        mask: ``[B, L]`` optional binary mask.
        initial_state: ``[B, D]`` state before position 0.

    Returns:
        ``[B, L, D]`` all hidden states.
    """
    if mask is not None:
        m = mask.unsqueeze(-1)
        log_decays = log_decays * m
        inputs = inputs * m

    # Range guard: if the cumulative log-decay could overflow float64, use the
    # stable doubling scan instead. This is virtually never hit for realistic
    # (geometric-init) decays and sequence lengths.
    cum_lower = log_decays.detach().sum(dim=1).min().item()
    if cum_lower < -_FLOAT64_LOG_LIMIT:
        return associative_scan(
            log_decays if mask is None else log_decays,  # mask already applied
            inputs if mask is None else inputs,
            mask=None,
        )

    orig_dtype = inputs.dtype
    log_a = log_decays.double()
    b = inputs.double()

    log_A = torch.cumsum(log_a, dim=1)  # [B, L, D]
    # Clamp purely for paranoia; the guard above already prevents overflow.
    log_A = log_A.clamp(min=-_FLOAT64_LOG_LIMIT, max=0.0)
    inv = torch.exp(-log_A)  # [B, L, D]
    acc = torch.cumsum(b * inv, dim=1)  # [B, L, D]
    h = torch.exp(log_A) * acc  # [B, L, D]
    if initial_state is not None:
        h = h + torch.exp(log_A) * initial_state.double().unsqueeze(1)
    return h.to(orig_dtype)


def chunked_scan(
    log_decays: torch.Tensor,
    inputs: torch.Tensor,
    mask: torch.Tensor | None = None,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hierarchical chunked scan — the V4 default.

    Splits the sequence into chunks of ``chunk_size``:

    1. **Local pass** — every chunk is scanned from a zero state in parallel
       (robust doubling scan over ``[B*NC, C, D]`` tensors).
    2. **Carry pass** — a tiny scan over the ``NC`` chunk transitions
       ``(A_c = prod(decays in chunk), B_c = local end state)`` propagates the
       true start state of every chunk, including a user-provided
       ``initial_state`` (state before position 0).
    3. **Correction** — every position is combined in parallel:
       ``h_j = exp(cumsum_j log_a) * state_start_chunk + h_local_j``.

    Complexity: O(N) work with ``O(log C)`` extra passes over chunk tensors;
    memory: O(N). Works in float32: strong decays underflow harmlessly to 0
    (the old state is truly forgotten) and no intermediate ever overflows.

    Args:
        log_decays: ``[B, L, D]`` log-decay values (``<= 0``).
        inputs: ``[B, L, D]`` input values.
        mask: ``[B, L]`` optional binary mask (1=valid, 0=padding; masked
            positions are identity: state is preserved).
        chunk_size: Number of positions per chunk.
        initial_state: ``[B, D]`` state before position 0 (default: zeros).

    Returns:
        ``(hiddens [B, L, D], final_state [B, D])`` — hidden state at every
        position, and the state *after* the last position (usable as the next
        chunk's ``initial_state`` for streaming long contexts).
    """
    B, L, D = inputs.shape
    if L == 0:
        empty = torch.zeros(B, 0, D, dtype=inputs.dtype, device=inputs.device)
        fin = (
            initial_state.clone() if initial_state is not None
            else torch.zeros(B, D, dtype=inputs.dtype, device=inputs.device)
        )
        return empty, fin

    if mask is not None:
        m = mask.unsqueeze(-1)
        log_decays = log_decays * m  # a = 1 where masked (identity)
        inputs = inputs * m  # b = 0 where masked

    C = max(1, int(chunk_size))

    if C >= L:
        # Single chunk: local scan + initial-state correction.
        h_local = _local_scan(log_decays, inputs)
        if initial_state is not None:
            P = torch.cumsum(log_decays, dim=1)  # [B, L, D] prefix (<= 0)
            h_local = h_local + torch.exp(P) * initial_state.unsqueeze(1)
        return h_local, h_local[:, -1, :].clone()

    Lp = ((L + C - 1) // C) * C
    if Lp != L:
        pad = torch.zeros(B, Lp - L, D, dtype=log_decays.dtype, device=log_decays.device)
        ld = torch.cat([log_decays, pad], dim=1)
        b = torch.cat([inputs, pad], dim=1)
    else:
        ld, b = log_decays, inputs
    NC = Lp // C

    ld = ld.view(B, NC, C, D)
    b = b.view(B, NC, C, D)

    # 1) Local scan per chunk from a zero state.
    ld_c = ld.reshape(B * NC, C, D)
    b_c = b.reshape(B * NC, C, D)
    h_local = _local_scan(ld_c, b_c).view(B, NC, C, D)
    Bc = h_local[:, :, -1, :].clone()  # [B, NC, D] chunk end states from zero

    # 2) Carry scan over chunks: s_{c+1} = A_c * s_c + Bc_c,  s_0 = initial_state.
    #    associative_scan returns the state *after* each chunk (from a zero
    #    start state); we then add the initial-state contribution and derive
    #    the "state before chunk c" by shifting by one.
    logA_chunk = ld.sum(dim=2)  # [B, NC, D] log of decay product per chunk
    s_after = associative_scan(logA_chunk, Bc, mask=None)  # state after chunk c (h0 = 0)
    if initial_state is not None:
        pref = torch.cumsum(logA_chunk, dim=1)  # prod_{k<=c} A_k
        s_after = s_after + torch.exp(pref) * initial_state.unsqueeze(1)
    if initial_state is not None:
        s_before = torch.cat([initial_state.unsqueeze(1), s_after[:, :-1]], dim=1)
    else:
        zero = torch.zeros(B, 1, D, dtype=s_after.dtype, device=s_after.device)
        s_before = torch.cat([zero, s_after[:, :-1]], dim=1)

    # 3) Correct every position in parallel.
    logA_in = torch.cumsum(ld, dim=2)  # [B, NC, C, D]
    h_full = h_local + torch.exp(logA_in) * s_before.unsqueeze(2)
    h_full = h_full.reshape(B, Lp, D)[:, :L, :]

    final = s_after[:, -1, :]  # state after the last chunk
    return h_full, final


def parallel_scan(
    log_decays: torch.Tensor,
    inputs: torch.Tensor,
    mask: torch.Tensor | None = None,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    """Default scan used by the model: fast hierarchical chunked scan (V4).

    Equivalent to :func:`chunked_scan`. Kept as the canonical entry point so
    callers do not need to know about the implementation details.

    Returns:
        ``(hiddens, final_state)`` — see :func:`chunked_scan`. For callers
        that only need the hiddens (e.g. the legacy V2 path), the final state
        can be ignored.
    """
    return chunked_scan(log_decays, inputs, mask, chunk_size=chunk_size, initial_state=initial_state)
