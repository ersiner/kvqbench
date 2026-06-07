"""kvqbench.methods.quarot — QuaRot (Hadamard rotation + RTN).

Apply a normalized Walsh-Hadamard along head_dim to BOTH K and V (spreads
per-channel outliers), then asymmetric groupwise RTN over head_dim (group =
head_dim = 128) with QuaRot's 0.95 clip ratio; store in the rotated frame and
apply the inverse Hadamard (H is symmetric => its own inverse) after dequant.
This matches QuaRot's KV scheme: head-wise Hadamard + per-(token, head) asymmetric
RTN over head_dim for both K and V. Sink/residual stay fp16.

Rotation addresses channel/direction outliers but not per-token magnitude variance.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from .. import common
from .base import Quantizer, is_passthrough_bits


class QuaRot(Quantizer):
    """Hadamard rotation along head_dim, then asymmetric RTN."""

    name = "quarot"
    fidelity = "approximate"
    deltas = {
        "hadamard": "Deterministic Sylvester-Walsh Hadamard instead of QuaRot's "
        "randomized fast-Hadamard kernel (equivalent in expectation for power-of-2 "
        "head_dim).",
        "scope": "Cache-only / tensor-level: the V Hadamard is applied directly to "
        "the V tile (QuaRot fuses it offline into W_v/W_out), and the Q-side rotation "
        "that cancels K's inside Q.K^T is not modeled (no attention-score interaction).",
    }

    def __init__(
        self,
        k_bits=2,
        v_bits=2,
        group_size=128,
        sink=0,
        residual=0,
        clip_ratio: float = 0.95,
        **kw,
    ):
        super().__init__(k_bits, v_bits, group_size, sink, residual, **kw)
        # Asymmetric quantization with a constant 0.95 clipping ratio (the value
        # QuaRot specifies; overridable via the ctor, mirroring kvquant's
        # outlier_frac knob).
        self.clip_ratio = float(clip_ratio)
        self._H_cache: Dict[Tuple[int, str], torch.Tensor] = {}

    def _H(self, D: int, device: torch.device) -> torch.Tensor:
        key = (D, str(device))
        H = self._H_cache.get(key)
        if H is None:
            H = common.hadamard_matrix(D, device=device, dtype=torch.float32)
            self._H_cache[key] = H
        return H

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
        H = self._H(D, body.device)
        Xr = common.apply_hadamard(body, H)                   # rotate channels
        code, scale, zero = common.rtn_quant_asym(
            Xr, bits, dim=reduce_dim, clip_ratio=self.clip_ratio
        )
        st["packed"] = common.pack_lowbit(code.to(torch.uint8), bits)
        st["numel_last"] = D
        st["scale"] = scale.to(torch.float16)
        st["zero"] = zero.to(torch.float16)
        return st

    def _dequant_one(self, st: Dict[str, Any]) -> torch.Tensor:
        done = self._dequant_prologue(st)
        if done is not None:
            return done
        bits = st["bits"]
        code = common.unpack_lowbit(st["packed"], bits, st["numel_last"]).to(torch.float32)
        Xr_hat = common.rtn_dequant(
            code, st["scale"].to(torch.float32), st["zero"].to(torch.float32)
        )
        D = st["numel_last"]
        H = self._H(D, Xr_hat.device)
        body_hat = common.apply_hadamard(Xr_hat, H).to(st["dtype"])  # inverse Hadamard
        return self._join(st["sink"], body_hat, st["residual"])

    def quantize(self, K: torch.Tensor, V: torch.Tensor) -> Dict[str, Any]:
        # QuaRot: head-wise Hadamard then asymmetric RTN groupwise over head_dim
        # (reduce_dim=-1) for BOTH K and V -- one scale/zero per (token, head).
        return {
            "K": self._quant_one(K, self.k_bits, reduce_dim=-1),
            "V": self._quant_one(V, self.v_bits, reduce_dim=-1),
        }

    def dequantize(self, state: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._dequant_one(state["K"]), self._dequant_one(state["V"])

    def bits_per_element(self, K: torch.Tensor, V: torch.Tensor) -> float:
        def _bpe(X: torch.Tensor, bits: int, reduce_dim: int) -> float:
            D, T = X.shape[-1], X.shape[-2]
            group = common.group_for_reduce_dim(reduce_dim, D, T)
            aux = common.rtn_aux_bits(group, 1)
            return bits + aux

        return 0.5 * (_bpe(K, self.k_bits, -1) + _bpe(V, self.v_bits, -1))
