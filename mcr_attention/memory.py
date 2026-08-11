# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Gerson Fabian Buenahora Ormaza (BUEORM). All rights reserved.
# Licensed under the GNU Affero General Public License v3.0 or later.
"""Multi-scale recurrent memory for MCR-Attention V4.0.

The original idea of MCR-Attention is preserved: **K linear recurrences
compress the whole context** (no fixed-size hard windows) **into K memory
state vectors**, and a tiny attention router later attends over those vectors
(see :mod:`mcr_attention.router`).

V4 memory differences vs V3 (math identical, implementation much faster):

1. **Batched scales.** All K scales live in one module with stacked weight
   tensors ``[K, ...]`` instead of a Python ``ModuleList`` of K separate
   modules. Training runs **one** einsum-based projection for all scales and
   **one** parallel scan over ``[B*K, N, d_state]`` instead of K sequential
   scans — drastically less Python overhead and fewer kernel launches.
2. **Chunked fp32 scan.** The recurrence is evaluated with the hierarchical
   chunked scan (:func:`mcr_attention.scan.chunked_scan`) in float32 instead
   of a float64 ``cumsum`` — same O(N) complexity, ~2x cheaper on CPU and far
   faster on GPU (no float64 penalty), with no numerical-regime limitations.
3. **Explicit state carry.** :meth:`MultiScaleMemory.forward_causal` accepts
   an optional ``states`` carry-in and returns the carry-out, so arbitrarily
   long contexts can be processed chunk-by-chunk with bounded memory while
   computing *exactly the same recurrence* as a full-sequence pass.

Recurrence per scale (parallel scan / single step): ``h_t = a_k * h_(t-1) + B_k @ e_t``
with element-wise decay ``a_k = exp(-softplus(lambda_k))`` in ``(0, 1)``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mcr_attention.config import MCRConfig
from mcr_attention.scan import chunked_scan, fast_linear_scan


def _geometric_lambda(window_length: int) -> float:
    """Return ``lambda`` so that ``exp(-softplus(lambda)) == exp(-1/L)``.

    Gives an effective decay horizon of roughly ``L`` tokens
    (contribution drops by ``1/e`` after ``L`` steps).
    """
    if window_length <= 0:
        window_length = 1
    target = 1.0 / window_length
    # inverse-softplus: lambda = log(e^target - 1)
    return math.log(math.expm1(target))


class MultiScaleMemory(nn.Module):
    """K independent recurrent scales, batched into stacked tensors.

    Parameters (all ``[K, ...]``):

    * ``lambda_param [K, d_state]`` — log-gate of the element-wise decay
      ``a = exp(-softplus(lambda))``.
    * ``B_weight [K, d_state, d_model]`` — input projection (no bias).
    * ``gate_weight [K, d_state, d_model]`` + ``gate_bias [K, d_state]`` —
      optional learned sigmoid input gate.
    * ``out_weight [K, d_model, d_state]`` — output projection.

    Shapes:

    * training   : ``x [B, N, d]`` -> ``C [B, N, K, d]`` (+ optional carry)
    * streaming  : ``e_t [B, d]``, ``h_prev [K, B, d_state]`` -> ``C [B, K, d]``
    """

    def __init__(self, config: MCRConfig) -> None:
        super().__init__()
        self.config = config
        self.num_scales = config.num_scales
        self.d_state = config.d_state
        self.d_model = config.d_model
        self.use_input_gate = config.use_input_gate
        self.chunk_size = getattr(config, "scan_chunk_size", 64)
        self.scan_mode = getattr(config, "scan_mode", "chunked")
        self.memory_impl = getattr(config, "memory_impl", "auto")
        K, d, ds = self.num_scales, self.d_model, self.d_state

        # Learnable decays: a = exp(-softplus(lambda)) in (0, 1) per channel.
        lambda_param = torch.zeros(K, ds)
        if config.init_scales_geometric:
            for k, L in enumerate(config.scale_lengths):
                lambda_param[k].fill_(_geometric_lambda(L))
        self.lambda_param = nn.Parameter(lambda_param)

        self.B_weight = nn.Parameter(torch.empty(K, ds, d))
        self.out_weight = nn.Parameter(torch.empty(K, d, ds))
        self._init_stacked(self.B_weight, 0)
        self._init_stacked(self.out_weight, 1)

        if self.use_input_gate:
            self.gate_weight = nn.Parameter(torch.empty(K, ds, d))
            self.gate_bias = nn.Parameter(torch.zeros(K, ds))
            self._init_stacked(self.gate_weight, 0)

    def _init_stacked(self, w: nn.Parameter, out_dim_axis: int) -> None:
        """Xavier init per scale slice (same distribution as V3's nn.Linear)."""
        with torch.no_grad():
            for k in range(self.num_scales):
                nn.init.xavier_uniform_(w[k])

    # ------------------------------------------------------------------ decays

    def log_decay(self) -> torch.Tensor:
        """``[K, d_state]`` log-decay (<= 0)."""
        return -F.softplus(self.lambda_param)

    # ------------------------------------------------------------------- scan

    def _scan(
        self,
        ld: torch.Tensor,
        pb: torch.Tensor,
        mask: torch.Tensor | None,
        init: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dispatch to the configured scan implementation.

        * ``"chunked"`` (default): Triton kernel on CUDA when available
          (``mcr-attention[triton]``), else the torch chunked scan.
        * ``"triton"``: force the Triton kernel (falls back with a warning).
        * ``"analytic"``: V3-style float64 cumsum scan.
        * ``"sequential"``: for-loop reference (debugging).

        Returns ``(hiddens [*, N, D], final_state [*, D])``.
        """
        if self.scan_mode in ("chunked", "triton"):
            if pb.is_cuda:
                from mcr_attention.triton_scan import triton_chunked_scan

                res = triton_chunked_scan(
                    ld, pb, mask, chunk_size=self.chunk_size, initial_state=init
                )
                if res is not None:
                    return res
                if self.scan_mode == "triton":
                    import warnings

                    warnings.warn(
                        "scan_mode='triton' requested but the Triton scan is "
                        "unavailable (install `mcr-attention[triton]` or use a "
                        "CUDA device); falling back to the chunked torch scan.",
                        stacklevel=2,
                    )
        if self.scan_mode == "analytic":
            hiddens = fast_linear_scan(ld, pb, mask, initial_state=init)
            return hiddens, hiddens[:, -1, :]
        if self.scan_mode == "sequential":
            from mcr_attention.scan import sequential_scan

            hiddens = sequential_scan(ld, pb, mask)
            if init is not None:
                P = torch.cumsum(ld, dim=1)
                hiddens = hiddens + torch.exp(P) * init.unsqueeze(1)
            return hiddens, hiddens[:, -1, :]
        return chunked_scan(ld, pb, mask, chunk_size=self.chunk_size, initial_state=init)

    # ----------------------------------------------------------------- training

    def forward_causal(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        states: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """Parallel scan over the full sequence (or a chunk with state carry).

        Args:
            x: ``[B, N, d_model]``.
            mask: ``[B, N]`` optional binary mask.
            states: ``[K, B, d_state]`` optional carry-in (state before
                position 0). Used by :meth:`~mcr_attention.model.MCRModel.forward_chunked`.

        Returns:
            If ``states is None``: ``C [B, N, K, d_model]``.
            Else: ``(C [B, N, K, d_model], new_states [K, B, d_state])``.
        """
        B, N, _ = x.shape
        K = self.num_scales
        log_a = self.log_decay()  # [K, d_state]

        # "auto": batched einsum on CUDA (tensor-core friendly), per-scale
        # loop on CPU (small GEMMs dispatch more efficiently there).
        if self.memory_impl == "auto":
            impl = "batched" if x.is_cuda else "looped"
        else:
            impl = self.memory_impl

        if impl == "looped":
            # V3-style per-scale Python loop (kept for benchmarking/debugging).
            C_list = []
            final_list = []
            for k in range(K):
                w_b = self.B_weight[k]  # [ds, d]
                proj = torch.einsum("di,bni->bnd", w_b, x)
                if self.use_input_gate:
                    g = (
                        torch.einsum("di,bni->bnd", self.gate_weight[k], x)
                        + self.gate_bias[k]
                    )
                    proj = proj * torch.sigmoid(g)
                ld_k = log_a[k].view(1, 1, self.d_state).expand(B, N, self.d_state)
                init_k = states[k] if states is not None else None  # [B, ds]
                h, final_k = self._scan(ld_k, proj, mask, init_k)
                C_list.append(torch.einsum("bnd,od->bno", h, self.out_weight[k]))
                final_list.append(final_k)
            C = torch.stack(C_list, dim=2)  # [B, N, K, d]
            if states is not None:
                return C, torch.stack(final_list, dim=0)  # [K, B, ds]
            return C

        # Batched input projections for all K scales at once -> [K, B, N, ds].
        projected = torch.einsum("kdi,bni->kbnd", self.B_weight, x)
        if self.use_input_gate:
            g = (
                torch.einsum("kdi,bni->kbnd", self.gate_weight, x)
                + self.gate_bias.view(K, 1, 1, self.d_state)
            )
            projected = projected * torch.sigmoid(g)

        ld = log_a.view(K, 1, 1, self.d_state).expand(K, B, N, self.d_state)
        ld = ld.reshape(K * B, N, self.d_state)
        pb = projected.reshape(K * B, N, self.d_state)

        # The scan operates on [K*B, N, ds]; replicate the mask per scale.
        scan_mask = None
        if mask is not None:
            scan_mask = mask.unsqueeze(1).expand(B, K, N).reshape(B * K, N)

        init = states.reshape(K * B, self.d_state) if states is not None else None
        hiddens, final = self._scan(ld, pb, scan_mask, init)
        hiddens = hiddens.view(K, B, N, self.d_state)

        C = torch.einsum("kbnd,kod->bnko", hiddens, self.out_weight)  # [B, N, K, d]
        if states is not None:
            return C, final.reshape(K, B, self.d_state)
        return C

    # ---------------------------------------------------------------- streaming

    def step(
        self, e_t: torch.Tensor, h_prev: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Streaming: update all K states for the current token.

        Args:
            e_t: ``[B, d_model]`` current representation.
            h_prev: ``[K, B, d_state]`` previous hidden states.

        Returns:
            (``C [B, K, d_model]`` memory output, ``h_new [K, B, d_state]``).
        """
        K = self.num_scales
        a = torch.exp(-F.softplus(self.lambda_param))  # [K, d_state]
        projected = torch.einsum("kdi,bi->kbd", self.B_weight, e_t)  # [K, B, ds]
        if self.use_input_gate:
            g = (
                torch.einsum("kdi,bi->kbd", self.gate_weight, e_t)
                + self.gate_bias.view(K, 1, self.d_state)
            )
            projected = projected * torch.sigmoid(g)
        h_new = a.unsqueeze(1) * h_prev + projected  # [K, B, ds]
        C = torch.einsum("kbd,kod->bko", h_new, self.out_weight)  # [B, K, d]
        return C, h_new

    def init_states(self, batch_size: int) -> torch.Tensor:
        """Zero state ``[K, batch, d_state]`` on the module's device."""
        device = self.lambda_param.device
        return torch.zeros(self.num_scales, batch_size, self.d_state, device=device)
