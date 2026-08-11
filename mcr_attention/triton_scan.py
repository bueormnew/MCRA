# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Optional Triton kernel for the MCR-Attention hierarchical chunked scan.

The scan is the hot inner loop of training (one pass per memory scale per
block per layer). This module provides a fused GPU implementation:

* **Kernel A** (:data:`_scan_kernel`, ``CORRECT=False``) — one program per
  (row, chunk) computes the local scan of that chunk from a zero state with
  the shifted-prefix closed form:
  ``h = exp(P - Pmin) * cumsum(b * exp(Pmin - P))`` (robust, fp32, O(C)
  work per program, thousands of programs in parallel).
* **Carry scan** (torch) — a tiny scan over the ``NC`` chunk transitions
  (``[B, NC, D]`` tensors) propagates the true start state of every chunk,
  including a user-supplied ``initial_state``.
* **Kernel B** (:data:`_scan_kernel`, ``CORRECT=True``) — adds the
  ``exp(P) * state_start`` contribution to every position in parallel.

This mirrors :func:`mcr_attention.scan.chunked_scan` exactly, replacing the
torch per-chunk passes with two fused kernels. It is a *blind* implementation
(written without a GPU to test on) — correctness is verified by the torch
reference in ``tests/test_triton_scan.py`` when a CUDA device is available,
and :func:`triton_chunked_scan` returns ``None`` (caller falls back to the
torch scan) whenever Triton is missing, the tensor is not on CUDA, or the
per-chunk log-decay range would overflow the fp32 closed form.

Requires ``triton>=2.1`` (optional extra: ``pip install mcr-attention[triton]``).
"""

from __future__ import annotations

import torch

# Above this per-chunk log-decay range, the fp32 closed form could overflow;
# fall back to the (robust) torch scan. Matches scan.py's threshold.
_FP32_SAFE_RANGE = 40.0

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - triton is optional
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _scan_kernel(
        ld_ptr,        # log-decays      [R, NC*C, D] flat, contiguous
        b_ptr,         # inputs          [R, NC*C, D] flat, contiguous
        s_ptr,         # start states    [R, D] (CORRECT=True: state before chunk)
        h_ptr,         # output          [R, NC*C, D] flat, contiguous
        NC,            # number of chunks per row
        C,             # chunk size (positions per chunk)
        D,             # state width
        BLOCK_C: tl.constexpr,  # next_power_of_2(C)
        BLOCK_D: tl.constexpr,  # next_power_of_2(D)
        CORRECT: tl.constexpr,  # False: local scan only; True: add exp(P)*s
    ):
        pid = tl.program_id(0).to(tl.int64)
        r = pid // NC
        nc = pid % NC

        offs_c = tl.arange(0, BLOCK_C).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        c_ok = offs_c < C
        d_ok = offs_d < D
        mask = c_ok[:, None] & d_ok[None, :]

        base = (r * NC + nc) * C * D
        idx = base + offs_c[:, None] * D + offs_d[None, :]

        log_a = tl.load(ld_ptr + idx, mask=mask, other=0.0)  # <= 0

        if CORRECT:
            # h = h_local + exp(prefix_log_decay) * state_start
            s0 = tl.load(s_ptr + r * D + offs_d, mask=d_ok, other=0.0)
            P = tl.cumsum(log_a, axis=0)  # [BLOCK_C, BLOCK_D], <= 0
            h = tl.load(h_ptr + idx, mask=mask, other=0.0) + tl.exp(P) * s0[None, :]
            tl.store(h_ptr + idx, h, mask=mask)
        else:
            # Local scan from zero state, shifted-prefix closed form.
            # Pmin - P <= 0 => exp(Pmin - P) <= 1; P - Pmin in [0, range<=40].
            bb = tl.load(b_ptr + idx, mask=mask, other=0.0)
            P = tl.cumsum(log_a, axis=0)
            Pmin = tl.min(P, axis=0, keep_dims=True)
            acc = tl.cumsum(bb * tl.exp(Pmin - P), axis=0)
            h = tl.exp(P - Pmin) * acc
            tl.store(h_ptr + idx, h, mask=mask)

else:  # pragma: no cover - stub keeps imports working without triton

    def _scan_kernel(*args, **kwargs):  # type: ignore[misc]
        raise RuntimeError("triton is not available")


def triton_chunked_scan(
    log_decays: torch.Tensor,
    inputs: torch.Tensor,
    mask: torch.Tensor | None = None,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Triton chunked scan — same contract as :func:`scan.chunked_scan`.

    Returns ``(hiddens [B, L, D], final_state [B, D])`` when the Triton path
    can run, or ``None`` to signal the caller to fall back to the torch scan.

    Args:
        log_decays: ``[B, L, D]`` log-decay values (``<= 0``).
        inputs: ``[B, L, D]`` input values.
        mask: ``[B, L]`` optional binary mask (1=valid, 0=padding).
        chunk_size: Positions per chunk (a parameter — no hardcoded size).
        initial_state: ``[B, D]`` state before position 0.
    """
    if not _HAS_TRITON:
        return None
    if not (log_decays.is_cuda and inputs.is_cuda):
        return None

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
        log_decays = log_decays * m
        inputs = inputs * m

    C = max(1, int(chunk_size))
    Lp = ((L + C - 1) // C) * C
    NC = max(1, Lp // C)
    if Lp != L:
        pad = torch.zeros(B, Lp - L, D, dtype=log_decays.dtype, device=log_decays.device)
        ld = torch.cat([log_decays, pad], dim=1)
        bb = torch.cat([inputs, pad], dim=1)
    else:
        ld, bb = log_decays, inputs

    # Safety guard: per-chunk total log-decay must stay within the fp32
    # closed-form range, else the doubling/torch fallback handles it.
    chunk_tot = ld.reshape(B, NC, C, D).sum(dim=2)  # [B, NC, D]
    if chunk_tot.min().item() < -_FP32_SAFE_RANGE:
        return None

    h = torch.empty_like(ld)
    s_before = torch.empty(B, NC, D, dtype=ld.dtype, device=ld.device)
    BLOCK_C = triton.next_power_of_2(C)
    BLOCK_D = triton.next_power_of_2(D)
    grid = (B * NC,)

    # Kernel A: local scans from zero state.
    _scan_kernel[grid](
        ld, bb, s_before, h, NC, C, D,
        BLOCK_C=BLOCK_C, BLOCK_D=BLOCK_D, CORRECT=False,
    )

    # Carry scan over chunks (tiny: [B, NC, D]).
    from mcr_attention.scan import associative_scan

    Bc = h.reshape(B, NC, C, D)[:, :, -1, :]  # chunk end states from zero
    s_after = associative_scan(chunk_tot, Bc, mask=None)
    if initial_state is not None:
        pref = torch.cumsum(chunk_tot, dim=1)
        s_after = s_after + torch.exp(pref) * initial_state.unsqueeze(1)
    if initial_state is not None:
        s_before = torch.cat([initial_state.unsqueeze(1), s_after[:, :-1]], dim=1)
    else:
        z = torch.zeros(B, 1, D, dtype=ld.dtype, device=ld.device)
        s_before = torch.cat([z, s_after[:, :-1]], dim=1)

    # Kernel B: add the true start-state contribution.
    _scan_kernel[grid](
        ld, bb, s_before, h, NC, C, D,
        BLOCK_C=BLOCK_C, BLOCK_D=BLOCK_D, CORRECT=True,
    )

    return h[:, :L, :], h[:, -1, :]
