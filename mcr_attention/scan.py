# SPDX-License-Identifier: BUEORM-MCR-CRL-1.0
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# BUEORM MCR-Attention Community & Research License v1.0 - Non-commercial use only.
# Contact: dalusx64@gmail.com | GitHub: bueormnew
"""Scan implementations for MCR-Attention linear recurrences."""

import torch
import torch.nn.functional as F


def sequential_scan(
    log_decays: torch.Tensor,
    inputs: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sequential (for-loop) implementation of the linear recurrence.

    Computes the recurrence h_t = a_t * h_(t-1) + b_t for each position t,
    where a_t = exp(log_decays[:, t, :]).

    For masked positions (mask=0), the hidden state is preserved unchanged:
        h_t = h_(t-1)

    This serves as a ground-truth reference implementation for testing the
    parallel associative scan.

    Args:
        log_decays: [B, L, D] — log of decay values (always <= 0 since a in (0,1))
        inputs: [B, L, D] — input values (B^(k) @ e_t)
        mask: [B, L] optional binary mask (1=valid, 0=padding)

    Returns:
        hiddens: [B, L, D] — all hidden states h_1, h_2, ..., h_L
    """
    B, L, D = inputs.shape
    hiddens = torch.zeros_like(inputs)  # [B, L, D]
    h = torch.zeros(B, D, device=inputs.device, dtype=inputs.dtype)  # h_0 = 0

    for t in range(L):
        a_t = torch.exp(log_decays[:, t, :])  # [B, D]
        b_t = inputs[:, t, :]  # [B, D]
        h_new = a_t * h + b_t  # [B, D]

        if mask is not None:
            # m_t: [B, 1] broadcast over D
            m_t = mask[:, t].unsqueeze(-1)  # [B, 1]
            # h_t = m_t * (a*h_(t-1) + b_t) + (1-m_t) * h_(t-1)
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
    """Parallel prefix scan for linear recurrence using iterative doubling.

    Computes the same recurrence as sequential_scan:
        h_t = exp(log_decays[:, t, :]) * h_(t-1) + inputs[:, t, :]

    Uses the associative operator:
        (A_2, b_2) ∘ (A_1, b_1) = (A_2 * A_1, A_2 * b_1 + b_2)

    In log-space for numerical stability:
        log_A_combined = log_A_2 + log_A_1  (addition in log-space = multiplication)
        b_combined = exp(log_A_2) * b_1 + b_2

    Complexity: O(N) total work, O(log N) parallel depth.

    This implementation uses standard PyTorch operations so that autograd
    can compute gradients automatically through the scan.

    Args:
        log_decays: [B, L, D] — log of decay values (should be <= 0 since a ∈ (0,1))
        inputs: [B, L, D] — input values (B^(k) @ e_t)
        mask: [B, L] optional binary mask (1=valid, 0=padding)

    Returns:
        hiddens: [B, L, D] — all hidden states h_1, h_2, ..., h_L
    """
    B, L, D = inputs.shape

    # Apply padding mask: set log_decay=0 (i.e. a=1, identity) and input=0
    # at masked positions so they don't contribute any state update.
    if mask is not None:
        m = mask.unsqueeze(-1)  # [B, L, 1]
        log_decays = log_decays * m  # log(1)=0 where masked
        inputs = inputs * m  # b_t=0 where masked

    # Iterative doubling prefix scan.
    # Each element holds (cumulative_log_decay, cumulative_input).
    # After the scan, h[i] contains the prefix sum up to position i.
    log_a = log_decays.clone()
    h = inputs.clone()

    stride = 1
    while stride < L:
        # Shift log_a and h to the right by `stride` positions.
        # Positions 0..stride-1 have no valid left neighbor at this stride,
        # so they get padded with identity values (log_a=0, h=0).
        shifted_log_a = F.pad(log_a[:, :-stride, :], (0, 0, stride, 0))
        shifted_h = F.pad(h[:, :-stride, :], (0, 0, stride, 0))

        # Combine current element with the element `stride` positions to the left:
        #   new_log_a[i] = log_a[i] + log_a[i - stride]
        #   new_h[i] = exp(log_a[i]) * h[i - stride] + h[i]
        log_a_new = log_a + shifted_log_a
        h_new = torch.exp(log_a) * shifted_h + h

        # Only update positions that have a valid left neighbor at this stride.
        # Positions 0..stride-1 keep their current values.
        update_mask = torch.zeros(L, device=inputs.device, dtype=inputs.dtype)
        update_mask[stride:] = 1.0
        update_mask = update_mask.unsqueeze(0).unsqueeze(-1)  # [1, L, 1]

        log_a = torch.where(update_mask.bool(), log_a_new, log_a)
        h = torch.where(update_mask.bool(), h_new, h)

        stride *= 2

    return h
