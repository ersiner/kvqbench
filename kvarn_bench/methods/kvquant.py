"""kvarn_bench.methods.kvquant — KVQuant uniform+outlier approximation.

Tensor-level approximation of KVQuant: per-CHANNEL uniform K, per-TOKEN uniform
V, plus an optional top-p% fp16 outlier mask kept in a sparse side store.

DOCUMENTED OMISSION: the full KVQuant uses non-uniform NUQ levels (sensitivity-
weighted / Fisher k-means) and pre-RoPE quantization. NUQ and Fisher require
offline calibration + a backward pass and are NOT isolatable at tensor level, so
they are omitted here. This uniform+outlier form therefore UNDER-estimates the
published KVQuant quality but captures the impactful dense-and-sparse behavior.
Pre-RoPE quantization is also omitted (synthetic/dumped tensors are treated as-is).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from .. import common
from .base import Quantizer, is_passthrough_bits


class KVQuant(Quantizer):
    """Per-channel K / per-token V uniform RTN + top-p% fp16 sparse outliers."""

    name = "kvquant"
    fidelity = "approximate"
    deltas = {
        "nuq": "Uniform RTN levels instead of KVQuant's non-uniform "
        "Fisher-weighted NUQ codebooks (the feature it is named for); this "
        "under-represents the published quality.",
        "outliers": "~1% fp16 sparse outliers via per-axis quantile thresholds; "
        "pre-RoPE quantization omitted.",
    }

    def __init__(
        self,
        k_bits=2,
        v_bits=2,
        group_size=128,
        sink=0,
        residual=0,
        outlier_frac: float = 0.01,
        **kw,
    ):
        super().__init__(k_bits, v_bits, group_size, sink, residual, **kw)
        self.outlier_frac = float(outlier_frac)

    def _quant_one(self, X: torch.Tensor, bits: int, reduce_dim: int) -> Dict[str, Any]:
        sink_s, body, res_s, n_sink, n_body, n_res = self._split(X)
        st: Dict[str, Any] = self._make_state_header(
            sink_s, res_s, n_body, X.dtype, bits, reduce_dim=reduce_dim
        )
        if is_passthrough_bits(bits):
            st["passthrough"] = body
            st["packed"] = None
            return st
        if n_body == 0:
            st["packed"] = None
            return st
        D = body.shape[-1]
        bodyf = body.to(torch.float32)
        mask = None
        outlier_vals = None
        Xd = bodyf
        if self.outlier_frac > 0.0:
            # threshold along the reduction axis (per-channel or per-token)
            thr = torch.quantile(
                bodyf.abs(), 1.0 - self.outlier_frac, dim=reduce_dim, keepdim=True
            )
            mask = bodyf.abs() >= thr
            outlier_vals = bodyf[mask].to(torch.float16)  # sparse fp16 store (values)
            Xd = bodyf.masked_fill(mask, 0.0)

        code, scale, zero = common.rtn_quant_asym(Xd, bits, dim=reduce_dim)
        st["packed"] = common.pack_lowbit(code.to(torch.uint8), bits)
        st["numel_last"] = D
        st["scale"] = scale.to(torch.float16)
        st["zero"] = zero.to(torch.float16)
        # sparse outlier store: boolean mask (packed to uint8) + fp16 values
        if mask is not None:
            st["mask_packed"] = common.pack_lowbit(mask.to(torch.uint8), 8)
            st["mask_numel"] = D
            st["outlier_vals"] = outlier_vals
        else:
            st["mask_packed"] = None
        return st

    def _dequant_one(self, st: Dict[str, Any]) -> torch.Tensor:
        done = self._dequant_prologue(st)
        if done is not None:
            return done
        bits = st["bits"]
        code = common.unpack_lowbit(st["packed"], bits, st["numel_last"]).to(torch.float32)
        body_hat = common.rtn_dequant(
            code, st["scale"].to(torch.float32), st["zero"].to(torch.float32)
        )
        if st.get("mask_packed") is not None:
            mask = common.unpack_lowbit(
                st["mask_packed"], 8, st["mask_numel"]
            ).to(torch.bool)
            mask = mask.view(body_hat.shape)
            body_hat = body_hat.clone()
            body_hat[mask] = st["outlier_vals"].to(torch.float32)
        body_hat = body_hat.to(st["dtype"])
        return self._join(st["sink"], body_hat, st["residual"])

    def quantize(self, K: torch.Tensor, V: torch.Tensor) -> Dict[str, Any]:
        # K per-channel (dim=-2), V per-token (dim=-1).
        return {
            "K": self._quant_one(K, self.k_bits, reduce_dim=-2),
            "V": self._quant_one(V, self.v_bits, reduce_dim=-1),
        }

    def dequantize(self, state: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._dequant_one(state["K"]), self._dequant_one(state["V"])

    def bits_per_element(self, K: torch.Tensor, V: torch.Tensor) -> float:
        # low-bit codes + aux (FP8 scale + FP16 zero) per group + sparse outlier
        # overhead. Each kept fp16 outlier costs ~16 bits for the value plus an
        # index; paper accounts ~+0.1-0.15 bits/elem at 1%.
        def _bpe(X: torch.Tensor, bits: int, reduce_dim: int) -> float:
            D, T = X.shape[-1], X.shape[-2]
            group = common.group_for_reduce_dim(reduce_dim, D, T)
            aux = common.rtn_aux_bits(group, 1)
            # sparse: keep outlier_frac of elements at fp16 value + ~16-bit index
            sparse = self.outlier_frac * 32.0
            return bits + aux + sparse

        return 0.5 * (_bpe(K, self.k_bits, -2) + _bpe(V, self.v_bits, -1))
