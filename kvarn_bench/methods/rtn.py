"""kvarn_bench.methods.rtn — round-to-nearest (RTN) at three granularities.

  RTNPerTensor  (name='rtn_tensor')   one scale/zero over the entire tensor.
  RTNPerToken   (name='rtn_token')    one scale/zero per token (reduce head_dim).
  RTNPerChannel (name='rtn_channel')  one scale/zero per channel (reduce seq_len).

All asymmetric affine; sink/residual tokens kept fp16. Body codes packed low-bit.
These span the granularity ladder from per-tensor (coarsest) to per-channel (finest).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from .. import common
from .base import Quantizer, is_passthrough_bits


class _RTNBase(Quantizer):
    """Shared RTN machinery; subclasses set ``_reduce_dim`` (None / -1 / -2)."""

    fidelity = "faithful"  # textbook asymmetric affine RTN; no canonical paper to diverge from
    _reduce_dim: Optional[int] = None

    def __init__(
        self,
        k_bits: int = 2,
        v_bits: int = 2,
        group_size: int = 128,
        sink: int = 0,
        residual: int = 0,
        clip_ratio: float = 1.0,
        **kw: Any,
    ) -> None:
        super().__init__(k_bits, v_bits, group_size, sink, residual, **kw)
        # Optional QuaRot-style clipping knob; DEFAULT 1.0 == no clip, so the
        # rtn_tensor/rtn_token/rtn_channel variants stay byte-identical.
        self.clip_ratio = float(clip_ratio)

    def _quant_one(self, X: torch.Tensor, bits: int) -> Dict[str, Any]:
        sink_s, body, res_s, n_sink, n_body, n_res = self._split(X)
        out: Dict[str, Any] = self._make_state_header(
            sink_s, res_s, n_body, X.dtype, bits
        )
        if is_passthrough_bits(bits):
            out["passthrough"] = body
            out["packed"] = None
            return out
        if n_body == 0:
            out["packed"] = None
            out["scale"] = None
            out["zero"] = None
            return out
        code, scale, zero = common.rtn_quant_asym(
            body, bits, dim=self._reduce_dim, clip_ratio=self.clip_ratio
        )
        code_u8 = code.to(torch.uint8)
        D = body.shape[-1]
        out["packed"] = common.pack_lowbit(code_u8, bits)
        out["numel_last"] = D
        out["scale"] = scale.to(torch.float16)
        out["zero"] = zero.to(torch.float16)
        return out

    def _dequant_one(self, st: Dict[str, Any]) -> torch.Tensor:
        done = self._dequant_prologue(st)
        if done is not None:
            return done
        sink_s = st["sink"]
        res_s = st["residual"]
        bits = st["bits"]
        code = common.unpack_lowbit(st["packed"], bits, st["numel_last"]).to(torch.float32)
        body_hat = common.rtn_dequant(
            code, st["scale"].to(torch.float32), st["zero"].to(torch.float32)
        )
        body_hat = body_hat.to(st["dtype"])
        return self._join(sink_s, body_hat, res_s)

    def quantize(self, K: torch.Tensor, V: torch.Tensor) -> Dict[str, Any]:
        return {"K": self._quant_one(K, self.k_bits), "V": self._quant_one(V, self.v_bits)}

    def dequantize(self, state: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._dequant_one(state["K"]), self._dequant_one(state["V"])

    def bits_per_element(self, K: torch.Tensor, V: torch.Tensor) -> float:
        # Paper-style accounting: low-bit codes + aux (FP8 scale + FP16 zero) per
        # group. The granularity sets the effective group size that one
        # scale/zero pair covers.
        def _bpe(X: torch.Tensor, bits: int) -> float:
            D = X.shape[-1]
            T = X.shape[-2]
            if self._reduce_dim is None:
                group = X.numel()  # one pair for the whole tensor
            elif self._reduce_dim == -1:
                group = D           # per-token: one pair per D elements
            else:  # -2 per-channel
                group = T           # per-channel: one pair per T elements
            aux = common.rtn_aux_bits(group, 1)
            return bits + aux

        return 0.5 * (_bpe(K, self.k_bits) + _bpe(V, self.v_bits))


class RTNPerTensor(_RTNBase):
    name = "rtn_tensor"
    _reduce_dim = None


class RTNPerToken(_RTNBase):
    name = "rtn_token"
    _reduce_dim = -1


class RTNPerChannel(_RTNBase):
    name = "rtn_channel"
    _reduce_dim = -2
