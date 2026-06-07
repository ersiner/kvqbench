"""kvqbench.methods.polarquant — PolarQuant (polar-coordinate key quantization).

PolarQuant (Wu et al., NeurIPS 2025; arXiv:2502.00527) quantizes the post-RoPE
KEY cache by splitting each key vector into consecutive 2-D pairs (the dimension
pairs RoPE jointly rotates) and re-encoding each pair in polar coordinates as
``(radius, angle)`` instead of ``(x, y)``. The radius is quantized per
pair-channel by min-max with NO zero-point (``r >= 0``); the angle is quantized
UNIFORMLY over ``[-pi, pi]``. This spreads channel-wise outliers (which appear in
only one of the two paired dimensions) onto a smooth radius/angle representation.

fidelity = approximate. Deltas: the canonical method quantizes K only (V stays
fp16); here V is also quantized (per-token RTN) so the method joins the shared
bit-width sweep. The decode-time LUT (a speed-only Cartesian remap -- PolarQuant
uses uniform angle bins, NOT a learned/k-means codebook) is omitted. (kvqbench
synthetic/dumped tensors are treated as-is; no RoPE is re-applied here.)
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from .. import common
from .base import Quantizer, is_passthrough_bits


class PolarQuant(Quantizer):
    """Per-pair polar (radius + uniform angle) K; per-token RTN V."""

    name = "polarquant"
    fidelity = "approximate"
    deltas = {
        "v-quant": "Canonical PolarQuant quantizes K only (V fp16); here V is "
        "quantized per-token RTN so the method joins the shared bit-width sweep.",
        "lut": "Omits the decode-time LUT (a speed-only Cartesian remap; "
        "PolarQuant uses uniform angle bins, not a learned/k-means codebook).",
    }

    # ------------------------------------------------------------------ K --
    def _quant_K(self, K: torch.Tensor) -> Dict[str, Any]:
        sink_s, body, res_s, n_sink, n_body, n_res = self._split(K)
        st: Dict[str, Any] = self._make_state_header(
            sink_s, res_s, n_body, K.dtype, self.k_bits
        )
        if is_passthrough_bits(self.k_bits):
            st["passthrough"] = body
            st["packed"] = None
            return st
        if n_body == 0:
            st["packed"] = None
            return st
        B, H, T, D = body.shape
        if D % 2 != 0:
            raise ValueError(f"PolarQuant needs an even head_dim, got {D}")
        bits = self.k_bits
        qmax = (1 << bits) - 1
        xf = body.to(torch.float32).view(B, H, T, D // 2, 2)
        x0, x1 = xf[..., 0], xf[..., 1]                          # [B,H,T,D/2]
        radius = torch.sqrt(x0 * x0 + x1 * x1)                   # >= 0
        angle = torch.atan2(x1, x0)                             # [-pi, pi]
        # radius: per pair-channel (reduce over tokens), zero-point-free RTN
        code_r, scale_r = common.rtn_quant_unsigned(radius, bits, dim=-2)  # scale [B,H,1,D/2]
        # angle: uniform over [-pi, pi] to `bits` levels
        angle_unit = (angle + torch.pi) / (2.0 * torch.pi)      # [0, 1]
        code_a = torch.clamp(torch.round(angle_unit * qmax), 0, qmax)
        st["packed_r"] = common.pack_lowbit(code_r.to(torch.uint8), bits)
        st["packed_a"] = common.pack_lowbit(code_a.to(torch.uint8), bits)
        st["scale_r"] = scale_r.squeeze(-2).to(torch.float16)   # [B,H,D/2]
        st["packed"] = st["packed_r"]  # non-None sentinel for the empty-cache guard
        st["B"], st["Hh"], st["T"], st["D"] = B, H, T, D
        return st

    def _dequant_K(self, st: Dict[str, Any]) -> torch.Tensor:
        done = self._dequant_prologue(st)
        if done is not None:
            return done
        bits = st["bits"]
        qmax = (1 << bits) - 1
        B, H, T, D = st["B"], st["Hh"], st["T"], st["D"]
        nh = D // 2
        code_r = common.unpack_lowbit(st["packed_r"], bits, nh).to(torch.float32).view(B, H, T, nh)
        code_a = common.unpack_lowbit(st["packed_a"], bits, nh).to(torch.float32).view(B, H, T, nh)
        scale_r = st["scale_r"].to(torch.float32).unsqueeze(-2)  # [B,H,1,nh]
        radius = code_r * scale_r
        angle = code_a / qmax * (2.0 * torch.pi) - torch.pi
        x0 = radius * torch.cos(angle)
        x1 = radius * torch.sin(angle)
        body = torch.stack([x0, x1], dim=-1).view(B, H, T, D).to(st["dtype"])
        return self._join(st["sink"], body, st["residual"])

    # ------------------------------------------------------------------ V --
    def _quant_V(self, V: torch.Tensor) -> Dict[str, Any]:
        sink_s, body, res_s, n_sink, n_body, n_res = self._split(V)
        st: Dict[str, Any] = self._make_state_header(
            sink_s, res_s, n_body, V.dtype, self.v_bits
        )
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

    # ----------------------------------------------------------------- API --
    def quantize(self, K: torch.Tensor, V: torch.Tensor) -> Dict[str, Any]:
        return {"K": self._quant_K(K), "V": self._quant_V(V)}

    def dequantize(self, state: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._dequant_K(state["K"]), self._dequant_V(state["V"])

    def bits_per_element(self, K: torch.Tensor, V: torch.Tensor) -> float:
        # K: one radius code + one angle code (k_bits each) per pair of channels
        # => k_bits/element, plus one fp8 radius scale per pair over T tokens.
        T, D = K.shape[-2], K.shape[-1]
        k_bpe = self.k_bits + 8.0 / (2.0 * T)
        # V: per-token RTN (scale + zero over D elements).
        v_bpe = self.v_bits + common.rtn_aux_bits(D, 1)
        return 0.5 * (k_bpe + v_bpe)
