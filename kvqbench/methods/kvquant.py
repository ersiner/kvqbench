"""kvqbench.methods.kvquant — KVQuant non-uniform (NUQ) + dense-and-sparse.

Tensor-level implementation of KVQuant (Hooper et al., arXiv:2401.18079): per-vector
affine normalization to [-1, 1] (per-CHANNEL for K, per-TOKEN for V) from two-sided
quantile thresholds, a ~1% fp16 dense-and-sparse outlier side store, and -- the
feature KVQuant is named for -- a DATA-DRIVEN NON-UNIFORM codebook (NUQ "signposts")
fit to the normalized body, one shared LUT per K / per V tensor, replacing uniform
RTN levels.

DOCUMENTED DELTAS (`deltas`): the published NUQ codebook is k-means *weighted by
the diagonal Fisher information* (gradient-squares from a calibration backward
pass). That sensitivity weighting is gradient/calibration-dependent and not
isolatable at tensor level, so the codebook here is fit by UNWEIGHTED (MSE) Lloyd
on the tensor at hand -- it recovers the non-uniform level placement but not the
Fisher reweighting. Pre-RoPE key quantization is also omitted (synthetic/dumped
tensors are consumed as-is). Both keep KVQuant honestly `approximate`.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from .. import common
from .base import Quantizer, is_passthrough_bits


class KVQuant(Quantizer):
    """Per-channel K / per-token V NUQ codebook + ~1% fp16 dense-and-sparse outliers."""

    name = "kvquant"
    fidelity = "approximate"
    deltas = {
        "nuq": "Non-uniform codebook fit by UNWEIGHTED (MSE) k-means/Lloyd on the "
        "tensor at hand, rather than KVQuant's Fisher-sensitivity-weighted k-means "
        "calibrated offline (Fisher needs gradients on a calibration set); recovers "
        "the non-uniform level placement but not the sensitivity reweighting.",
        "outliers": "~1% fp16 dense-and-sparse outliers via two-sided per-vector "
        "quantile thresholds; pre-RoPE key quantization omitted.",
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

        # Per-vector affine normalization to [-1, 1] from two-sided quantile
        # thresholds (per-CHANNEL for K via reduce_dim=-2, per-TOKEN for V via -1).
        p = self.outlier_frac
        if p > 0.0:
            q_lo = torch.quantile(bodyf, p / 2.0, dim=reduce_dim, keepdim=True)
            q_hi = torch.quantile(bodyf, 1.0 - p / 2.0, dim=reduce_dim, keepdim=True)
        else:
            q_lo = bodyf.amin(dim=reduce_dim, keepdim=True)
            q_hi = bodyf.amax(dim=reduce_dim, keepdim=True)
        offset = 0.5 * (q_hi + q_lo)
        rng = (0.5 * (q_hi - q_lo)).clamp_min(1e-8)
        x_norm = (bodyf - offset) / rng                     # ~[-1,1] for the kept mass

        # Dense-and-sparse: the mass beyond [-1,1] is the sparse outlier set, kept in
        # fp16 and EXCLUDED from the codebook fit; the dense path clamps to [-1,1].
        mask = x_norm.abs() > 1.0 if p > 0.0 else None
        x_norm = x_norm.clamp(-1.0, 1.0)

        # NUQ: one shared non-uniform LUT per tensor, fit to the non-outlier body.
        fit_vals = x_norm[~mask] if mask is not None else x_norm
        centroids = common.nuq_codebook(fit_vals, bits)     # [2^bits], fp32
        code = common.nuq_quantize(x_norm, centroids)       # nearest-signpost idx

        st["packed"] = common.pack_lowbit(code.to(torch.uint8), bits)
        st["numel_last"] = D
        st["offset"] = offset.to(torch.float16)
        st["range"] = rng.to(torch.float16)
        st["centroids"] = centroids.to(torch.float16)
        # Sparse outliers in COO form: a flat int32 index + fp16 value per kept
        # element. Far cheaper than a dense per-element bitmap (~0.48 vs 8 bits/elem
        # at 1%) and consistent with the bit-budget accounting in bits_per_element.
        if mask is not None and bool(mask.any()):
            st["outlier_idx"] = mask.reshape(-1).nonzero(as_tuple=True)[0].to(torch.int32)
            st["outlier_vals"] = bodyf[mask].to(torch.float16)
        else:
            st["outlier_idx"] = None
        return st

    def _dequant_one(self, st: Dict[str, Any]) -> torch.Tensor:
        done = self._dequant_prologue(st)
        if done is not None:
            return done
        bits = st["bits"]
        code = common.unpack_lowbit(st["packed"], bits, st["numel_last"]).to(torch.long)
        centroids = st["centroids"].to(torch.float32)
        body_hat = centroids[code]                          # un-normalized in [-1,1]
        body_hat = body_hat * st["range"].to(torch.float32) + st["offset"].to(torch.float32)
        if st.get("outlier_idx") is not None:
            shp = body_hat.shape
            flat = body_hat.reshape(-1).clone()
            flat[st["outlier_idx"].to(torch.long)] = st["outlier_vals"].to(torch.float32)
            body_hat = flat.reshape(shp)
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
        # low-bit codes + per-group affine (fp16 offset + fp16 range) + a shared
        # 2^bits-entry fp16 LUT amortized over the whole tile + COO sparse outliers
        # (fp16 value + int32 flat index per kept element = 48 bits each).
        def _bpe(X: torch.Tensor, bits: int, reduce_dim: int) -> float:
            D, T = X.shape[-1], X.shape[-2]
            group = common.group_for_reduce_dim(reduce_dim, D, T)
            affine = common.aux_bits(2, group, 16.0)        # fp16 offset + fp16 range
            lut = (1 << bits) * 16.0 / max(1, T * D)         # shared LUT, per tensor
            sparse = self.outlier_frac * (16.0 + 32.0)       # fp16 value + int32 index
            return bits + affine + lut + sparse

        return 0.5 * (_bpe(K, self.k_bits, -2) + _bpe(V, self.v_bits, -1))
