"""kvarn_bench.methods.kivi — KIVI baseline.

Per-CHANNEL grouped K (group along the token axis), per-TOKEN grouped V (group
along the channel axis). Asymmetric RTN, single scale+zero per group. No
rotation, no variance normalization. Native default G=32; run G=128 to match
KVarN. Sink/residual tokens stay fp16.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from .. import common
from .base import Quantizer, is_passthrough_bits


def _group_quant(x: torch.Tensor, bits: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric RTN over the LAST axis (one group). Returns (code,scale,zero).

    code in [0, 2^bits-1] (float), scale/zero broadcast-shaped [...,1].
    """
    qmax = (1 << bits) - 1
    xf = x.to(torch.float32)
    z = xf.amin(-1, keepdim=True)
    s = ((xf.amax(-1, keepdim=True) - z) / qmax).clamp_min(1e-8)
    code = torch.clamp(torch.round((xf - z) / s), 0, qmax)
    return code, s, z


class KIVI(Quantizer):
    """KIVI: per-channel grouped K, per-token grouped V (asymmetric RTN)."""

    name = "kivi"

    def __init__(self, k_bits=2, v_bits=2, group_size=128, sink=0, residual=0, **kw):
        super().__init__(k_bits, v_bits, group_size, sink, residual, **kw)

    # -- K: per-channel, group along token axis ----------------------------
    def _quant_K(self, K: torch.Tensor) -> Dict[str, Any]:
        sink_s, body, res_s, n_sink, n_body, n_res = self._split(K)
        st: Dict[str, Any] = {
            "sink": sink_s, "residual": res_s,
            "n_sink": n_sink, "n_body": n_body, "n_res": n_res,
            "shape": tuple(K.shape), "dtype": K.dtype, "bits": self.k_bits,
        }
        if is_passthrough_bits(self.k_bits):
            st["passthrough"] = body
            st["packed"] = None
            return st
        if n_body == 0:
            st["packed"] = None
            return st
        G = self.group_size
        if n_body % G != 0:
            raise ValueError(
                f"KIVI K body length {n_body} must be divisible by group_size {G}"
            )
        B, H, T, D = body.shape
        # -> [B,H,D,T] channels x tokens, group token axis into chunks of G
        Kt = body.permute(0, 1, 3, 2).contiguous()            # [B,H,D,T]
        Kt = Kt.view(B, H, D, T // G, G)                      # [B,H,D,nG,G]
        code, scale, zero = _group_quant(Kt, self.k_bits)     # code [B,H,D,nG,G]
        st["packed"] = common.pack_lowbit(code.to(torch.uint8), self.k_bits)
        st["scale"] = scale.squeeze(-1).to(torch.float16)     # [B,H,D,nG]
        st["zero"] = zero.squeeze(-1).to(torch.float16)
        st["B"], st["H"], st["T"], st["D"], st["G"] = B, H, T, D, G
        return st

    def _dequant_K(self, st: Dict[str, Any]) -> torch.Tensor:
        if "passthrough" in st:
            return self._join(st["sink"], st["passthrough"], st["residual"])
        if st["packed"] is None:
            empty = st["sink"][..., :0, :]
            return self._join(st["sink"], empty, st["residual"])
        bits = st["bits"]
        B, H, T, D, G = st["B"], st["H"], st["T"], st["D"], st["G"]
        code = common.unpack_lowbit(st["packed"], bits, G).to(torch.float32)  # [B,H,D,nG,G]
        scale = st["scale"].to(torch.float32).unsqueeze(-1)
        zero = st["zero"].to(torch.float32).unsqueeze(-1)
        Kt = code * scale + zero                              # [B,H,D,nG,G]
        Kt = Kt.view(B, H, D, T)                             # [B,H,D,T]
        body_hat = Kt.permute(0, 1, 3, 2).contiguous().to(st["dtype"])  # [B,H,T,D]
        return self._join(st["sink"], body_hat, st["residual"])

    # -- V: per-token, group along channel axis ----------------------------
    def _quant_V(self, V: torch.Tensor) -> Dict[str, Any]:
        sink_s, body, res_s, n_sink, n_body, n_res = self._split(V)
        st: Dict[str, Any] = {
            "sink": sink_s, "residual": res_s,
            "n_sink": n_sink, "n_body": n_body, "n_res": n_res,
            "shape": tuple(V.shape), "dtype": V.dtype, "bits": self.v_bits,
        }
        if is_passthrough_bits(self.v_bits):
            st["passthrough"] = body
            st["packed"] = None
            return st
        if n_body == 0:
            st["packed"] = None
            return st
        G = self.group_size
        B, H, T, D = body.shape
        if D % G != 0:
            raise ValueError(
                f"KIVI V head_dim {D} must be divisible by group_size {G}"
            )
        Vg = body.view(B, H, T, D // G, G)                   # [B,H,T,nG,G]
        code, scale, zero = _group_quant(Vg, self.v_bits)
        st["packed"] = common.pack_lowbit(code.to(torch.uint8), self.v_bits)
        st["scale"] = scale.squeeze(-1).to(torch.float16)     # [B,H,T,nG]
        st["zero"] = zero.squeeze(-1).to(torch.float16)
        st["B"], st["H"], st["T"], st["D"], st["G"] = B, H, T, D, G
        return st

    def _dequant_V(self, st: Dict[str, Any]) -> torch.Tensor:
        if "passthrough" in st:
            return self._join(st["sink"], st["passthrough"], st["residual"])
        if st["packed"] is None:
            empty = st["sink"][..., :0, :]
            return self._join(st["sink"], empty, st["residual"])
        bits = st["bits"]
        B, H, T, D, G = st["B"], st["H"], st["T"], st["D"], st["G"]
        code = common.unpack_lowbit(st["packed"], bits, G).to(torch.float32)  # [B,H,T,nG,G]
        scale = st["scale"].to(torch.float32).unsqueeze(-1)
        zero = st["zero"].to(torch.float32).unsqueeze(-1)
        Vg = code * scale + zero
        body_hat = Vg.view(B, H, T, D).to(st["dtype"])
        return self._join(st["sink"], body_hat, st["residual"])

    # -- API ----------------------------------------------------------------
    def quantize(self, K: torch.Tensor, V: torch.Tensor) -> Dict[str, Any]:
        return {"K": self._quant_K(K), "V": self._quant_V(V)}

    def dequantize(self, state: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._dequant_K(state["K"]), self._dequant_V(state["V"])

    def bits_per_element(self, K: torch.Tensor, V: torch.Tensor) -> float:
        # Per group: low-bit code + one FP8 scale + one FP16 zero over G elements.
        aux = common.aux_bits(1, self.group_size, 8.0) + common.aux_bits(1, self.group_size, 16.0)
        return 0.5 * ((self.k_bits + aux) + (self.v_bits + aux))
