"""kvqbench.methods.kitty — Kitty (dynamic channel-wise precision boost).

Kitty (Xia et al., MLSys 2026; arXiv:2511.18643) quantizes the KEY cache to a low
bit-width by default but boosts a small top fraction of channels to a higher
bit-width. Channel importance is a runtime MAGNITUDE score ``s_i = mean_t|x_{i,t}|``
(mean absolute value per channel) -- the top ``keep_fraction`` channels are kept at
``high_bits`` and the rest at ``low_bits``. The VALUE cache uses per-token
quantization.

fidelity = approximate. Deltas: omits Kitty's system half -- the page-centric
two-tensor unified-2-bit decomposition + Triton dequant kernels (numerics-neutral;
Kitty uses its OWN page layout, not vLLM's). In the shared bit-width sweep
``low_bits`` follows the swept width and ``high_bits`` is the next pack level up.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from .. import common
from .base import Quantizer, is_passthrough_bits

# Next valid pack bit-width strictly above the base (the +precision boost level).
_BOOST = {2: 4, 3: 4, 4: 8, 8: 8}


def _pad_to(n: int, mult: int) -> int:
    return ((n + mult - 1) // mult) * mult


class Kitty(Quantizer):
    """Magnitude-ranked mixed-precision K (low base + high boost); per-token RTN V."""

    name = "kitty"
    fidelity = "approximate"
    deltas = {
        "layout": "Omits Kitty's page-centric two-tensor unified-2-bit "
        "decomposition + Triton dequant kernels (system-only; numerics-neutral; "
        "Kitty uses its own page layout, not vLLM's).",
    }

    def __init__(self, k_bits=2, v_bits=2, group_size=128, sink=0, residual=0,
                 keep_fraction: float = 0.125, **kw):
        super().__init__(k_bits, v_bits, group_size, sink, residual, **kw)
        self.keep_fraction = float(keep_fraction)

    # -- K: magnitude-ranked mixed precision (low base + high boost) ---------
    def _quant_K(self, K: torch.Tensor) -> Dict[str, Any]:
        sink_s, body, res_s, n_sink, n_body, n_res = self._split(K)
        low = self.k_bits
        st: Dict[str, Any] = self._make_state_header(sink_s, res_s, n_body, K.dtype, low)
        if is_passthrough_bits(low):
            st["passthrough"] = body
            st["packed"] = None
            return st
        if n_body == 0:
            st["packed"] = None
            return st
        high = _BOOST.get(low, low)
        B, H, T, D = body.shape
        bodyf = body.to(torch.float32)
        # low-bits per-channel RTN over ALL channels (reduce over tokens).
        code_lo, scale_lo, zero_lo = common.rtn_quant_asym(bodyf, low, dim=-2)
        st["packed_lo"] = common.pack_lowbit(code_lo.to(torch.uint8), low)
        st["scale_lo"] = scale_lo.squeeze(-2).to(torch.float16)   # [B,H,D]
        st["zero_lo"] = zero_lo.squeeze(-2).to(torch.float16)
        st["low_bits"] = low
        st["packed"] = st["packed_lo"]  # non-None sentinel for the empty-cache guard
        st["B"], st["Hh"], st["T"], st["D"] = B, H, T, D
        # boost the top keep_fraction channels (by mean-abs magnitude) to high bits.
        n_keep = int(round(self.keep_fraction * D)) if high > low else 0
        if n_keep > 0:
            score = bodyf.abs().mean(dim=(0, 1, 2))               # [D] per-channel mean-abs
            keep_idx = torch.sort(torch.topk(score, n_keep).indices)[0]  # sorted for determinism
            hb = bodyf.index_select(-1, keep_idx)                 # [B,H,T,n_keep]
            code_hi, scale_hi, zero_hi = common.rtn_quant_asym(hb, high, dim=-2)
            pack = 8 // high
            pad = _pad_to(n_keep, pack) - n_keep
            if pad:
                code_hi = torch.nn.functional.pad(code_hi, (0, pad))
            st["packed_hi"] = common.pack_lowbit(code_hi.to(torch.uint8), high)
            st["scale_hi"] = scale_hi.squeeze(-2).to(torch.float16)  # [B,H,n_keep]
            st["zero_hi"] = zero_hi.squeeze(-2).to(torch.float16)
            st["keep_idx"] = keep_idx.to(torch.int64)
            st["n_keep"] = int(n_keep)
            st["high_bits"] = high
        else:
            st["n_keep"] = 0
        return st

    def _dequant_K(self, st: Dict[str, Any]) -> torch.Tensor:
        done = self._dequant_prologue(st)
        if done is not None:
            return done
        B, H, T, D = st["B"], st["Hh"], st["T"], st["D"]
        low = st["low_bits"]
        code_lo = common.unpack_lowbit(st["packed_lo"], low, D).to(torch.float32)
        body = common.rtn_dequant(
            code_lo,
            st["scale_lo"].to(torch.float32).unsqueeze(-2),
            st["zero_lo"].to(torch.float32).unsqueeze(-2),
        )  # [B,H,T,D]
        if st.get("n_keep", 0) > 0:
            high = st["high_bits"]
            n_keep = st["n_keep"]
            pack = 8 // high
            n_pad = _pad_to(n_keep, pack)
            code_hi = common.unpack_lowbit(st["packed_hi"], high, n_pad).to(torch.float32)[..., :n_keep]
            hi = common.rtn_dequant(
                code_hi,
                st["scale_hi"].to(torch.float32).unsqueeze(-2),
                st["zero_hi"].to(torch.float32).unsqueeze(-2),
            )  # [B,H,T,n_keep]
            body = body.clone()
            body.index_copy_(-1, st["keep_idx"].to(body.device), hi)
        return self._join(st["sink"], body.to(st["dtype"]), st["residual"])

    # -- V: per-token RTN ---------------------------------------------------
    def _quant_V(self, V: torch.Tensor) -> Dict[str, Any]:
        sink_s, body, res_s, n_sink, n_body, n_res = self._split(V)
        st: Dict[str, Any] = self._make_state_header(sink_s, res_s, n_body, V.dtype, self.v_bits)
        if is_passthrough_bits(self.v_bits):
            st["passthrough"] = body
            st["packed"] = None
            return st
        if n_body == 0:
            st["packed"] = None
            return st
        D = body.shape[-1]
        code, scale, zero = common.rtn_quant_asym(body, self.v_bits, dim=-1)
        st["packed"] = common.pack_lowbit(code.to(torch.uint8), self.v_bits)
        st["numel_last"] = D
        st["scale"] = scale.to(torch.float16)
        st["zero"] = zero.to(torch.float16)
        return st

    def _dequant_V(self, st: Dict[str, Any]) -> torch.Tensor:
        done = self._dequant_prologue(st)
        if done is not None:
            return done
        bits = st["bits"]
        code = common.unpack_lowbit(st["packed"], bits, st["numel_last"]).to(torch.float32)
        body = common.rtn_dequant(
            code, st["scale"].to(torch.float32), st["zero"].to(torch.float32)
        )
        return self._join(st["sink"], body.to(st["dtype"]), st["residual"])

    # -- API ----------------------------------------------------------------
    def quantize(self, K: torch.Tensor, V: torch.Tensor) -> Dict[str, Any]:
        return {"K": self._quant_K(K), "V": self._quant_V(V)}

    def dequantize(self, state: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._dequant_K(state["K"]), self._dequant_V(state["V"])

    def bits_per_element(self, K: torch.Tensor, V: torch.Tensor) -> float:
        T, D = K.shape[-2], K.shape[-1]
        low = self.k_bits
        high = _BOOST.get(low, low)
        kf = self.keep_fraction if high > low else 0.0
        aux = common.rtn_aux_bits(T, 1)  # per-channel scale+zero over T tokens
        k_bpe = (low + aux) + kf * (high + aux)
        v_bpe = self.v_bits + common.rtn_aux_bits(D, 1)
        return 0.5 * (k_bpe + v_bpe)
