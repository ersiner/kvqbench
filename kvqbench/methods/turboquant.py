"""kvqbench.methods.turboquant — TurboQuant (rotation + Lloyd-Max codebook).

TurboQuant (Zandieh et al., ICLR 2026; arXiv:2504.19874) is a data-oblivious
vector quantizer with near-optimal distortion: it randomly rotates each vector (so
coordinates become near-Gaussian and near-independent) and then applies an
MSE-OPTIMAL per-coordinate Lloyd-Max scalar quantizer (codebooks precomputed per
bit-width). Its inner-product variant adds a 1-bit QJL residual transform for an
unbiased dot-product estimate.

fidelity = approximate. Deltas: a deterministic Walsh-Hadamard rotation stands in
for the QR-of-Gaussian random rotation (same near-Gaussian shaping in expectation);
the 1-bit QJL residual correction is omitted (the reconstruction path here does not
need the unbiased inner-product estimator); optimality proofs / fused kernels are
out of scope. The two load-bearing pieces -- the rotation and the per-coordinate
Lloyd-Max codebook (vs uniform RTN) -- are kept.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from .. import common
from .base import Quantizer, is_passthrough_bits


class TurboQuant(Quantizer):
    """Hadamard rotation + per-coordinate Lloyd-Max (Gaussian-optimal) quant."""

    name = "turboquant"
    fidelity = "approximate"
    deltas = {
        "rotation": "Deterministic Walsh-Hadamard rotation stands in for "
        "TurboQuant's QR-of-Gaussian random rotation (same near-Gaussian shaping).",
        "qjl": "Omits the 1-bit QJL residual transform (TurboQuant's unbiased "
        "inner-product estimator); the reconstruction path does not require it.",
    }

    def __init__(self, k_bits=2, v_bits=2, group_size=128, sink=0, residual=0, **kw):
        super().__init__(k_bits, v_bits, group_size, sink, residual, **kw)
        self._H_cache: Dict[Tuple[int, str], torch.Tensor] = {}

    def _H(self, D: int, device: torch.device) -> torch.Tensor:
        key = (D, str(device))
        H = self._H_cache.get(key)
        if H is None:
            H = common.hadamard_matrix(D, device=device, dtype=torch.float32)
            self._H_cache[key] = H
        return H

    def _quant_one(self, X: torch.Tensor, bits: int) -> Dict[str, Any]:
        sink_s, body, res_s, n_sink, n_body, n_res = self._split(X)
        st: Dict[str, Any] = self._make_state_header(
            sink_s, res_s, n_body, X.dtype, bits
        )
        if is_passthrough_bits(bits):
            st["passthrough"] = body
            st["packed"] = None
            return st
        if n_body == 0:
            st["packed"] = None
            return st
        D = body.shape[-1]
        H = self._H(D, body.device)
        Xr = common.apply_hadamard(body.to(torch.float32), H)   # rotate channels
        # per-token scale -> normalize each token's rotated vector to ~unit std,
        # so the standard-normal Lloyd-Max codebook applies.
        scale = Xr.std(dim=-1, keepdim=True).clamp_min(1e-8)     # [...,T,1]
        code, _ = common.lloyd_max_quantize(Xr / scale, bits)   # nearest-centroid idx
        st["packed"] = common.pack_lowbit(code.to(torch.uint8), bits)
        st["numel_last"] = D
        st["scale"] = scale.squeeze(-1).to(torch.float16)        # [...,T]
        return st

    def _dequant_one(self, st: Dict[str, Any]) -> torch.Tensor:
        done = self._dequant_prologue(st)
        if done is not None:
            return done
        bits = st["bits"]
        D = st["numel_last"]
        code = common.unpack_lowbit(st["packed"], bits, D).to(torch.long)
        centroids = common.lloyd_max_codebook(bits).to(code.device)
        Xr_hat = centroids[code] * st["scale"].to(torch.float32).unsqueeze(-1)
        H = self._H(D, Xr_hat.device)
        body = common.apply_hadamard(Xr_hat, H).to(st["dtype"])  # inverse Hadamard
        return self._join(st["sink"], body, st["residual"])

    def quantize(self, K: torch.Tensor, V: torch.Tensor) -> Dict[str, Any]:
        return {"K": self._quant_one(K, self.k_bits), "V": self._quant_one(V, self.v_bits)}

    def dequantize(self, state: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._dequant_one(state["K"]), self._dequant_one(state["V"])

    def bits_per_element(self, K: torch.Tensor, V: torch.Tensor) -> float:
        # codes (bits) + one fp8 per-token scale over D elements (no zero-point;
        # the Lloyd-Max codebook is signed/centered). Centroids are a shared
        # constant, not stored per state.
        D = K.shape[-1]
        aux = 8.0 / D
        return 0.5 * ((self.k_bits + aux) + (self.v_bits + aux))
