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
  for realistic configs).

The recurrence has the closed-form solution::

    log_A_t = cumsum(log_a)              # cumulative log-decay
    h_t     = exp(log_A_t) * cumsum(b * exp(-log_A_t))

which is a single fused :func:`~torch.cumsum` per channel — true O(N) work.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# float64 can represent exp() up to ~709; leave generous headroom.
_FLOAT64_LOG_LIMIT = 700.0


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
    return h.to(orig_dtype)


def parallel_scan(
    log_decays: torch.Tensor,
    inputs: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Default scan used by the model: fast O(N) analytic scan.

    Equivalent to :func:`fast_linear_scan`; kept as the canonical entry point
    so callers do not need to know about the implementation/fallback details.
    """
    return fast_linear_scan(log_decays, inputs, mask)
