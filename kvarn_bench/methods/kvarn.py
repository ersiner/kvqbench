"""kvarn_bench.methods.kvarn — KVarN (proposed).

Per head, per G=128-token tile:
    CACHE
      -> Hadamard rotation along head_dim (QuaRot layout, H=H^T=H^-1)
      -> dual-axis VarN (log-domain alternating std balancing, online)
      -> asymmetric per-ROW RTN (K: per-channel, V: per-token)
      -> scale absorption (fold RTN scale+zero into the matching sinkhorn axis)
Dequant reconstructs in the rotated frame, then applies the inverse Hadamard.

K tile orientation [D, group] (channels x tokens): absorb into per-channel axis.
V tile orientation [group, D] (tokens x channels): absorb into per-token axis.
Both quantize per-row of their own oriented tile.

Faithful to reference_source/{sinkhorn,kvarn_store,kvarn_decode}.py. All tiles
across batch/head/token-group are stacked into one batched VarN call (no python
loop over tiles). Sink/residual tokens stay fp16.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from .. import common
from .base import Quantizer, is_passthrough_bits


def _rtn_per_row(M: torch.Tensor, bits: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric per-ROW RTN over the last axis (whole row = one group).

    zp = row-min, scale = (row max - min)/qmax clamp_min 1e-10. Returns
    (code float [.,R,C], scale [.,R,1], zp [.,R,1]). Matches reference
    ``_asymmetric_rtn_per_row``.
    """
    qmax = (1 << bits) - 1
    lo = M.amin(dim=-1, keepdim=True)
    hi = M.amax(dim=-1, keepdim=True)
    scale = ((hi - lo) / qmax).clamp_min(1e-10)
    zp = lo
    code = torch.clamp(torch.round((M - zp) / scale), 0, qmax)
    return code, scale, zp


class KVarN(Quantizer):
    """KVarN: Hadamard -> dual-axis VarN -> per-row RTN -> scale absorption."""

    name = "kvarn"

    def __init__(
        self,
        k_bits=4,
        v_bits=2,
        group_size=128,
        sink=0,
        residual=0,
        sinkhorn_iters: int = 16,
        use_hadamard: bool = True,
        use_varn: bool = True,
        **kw,
    ):
        # Paper headline is 2/2; shipped public preset is k4v2 (4-bit K, 2-bit V).
        super().__init__(k_bits, v_bits, group_size, sink, residual, **kw)
        self.sinkhorn_iters = int(sinkhorn_iters)
        # Ablation flags: build VarN-only (use_hadamard=False), Hadamard-only
        # (use_varn=False), or KIVI-grouped-RTN (both False) variants from the
        # same class. Defaults reproduce full KVarN.
        self.use_hadamard = bool(use_hadamard)
        self.use_varn = bool(use_varn)
        self._H_cache: Dict[Tuple[int, str], torch.Tensor] = {}

    def _maybe_rot(self, x: torch.Tensor, Hmat: torch.Tensor) -> torch.Tensor:
        """Hadamard rotation along head_dim if enabled, else identity."""
        if self.use_hadamard:
            return common.apply_hadamard(x, Hmat)
        return x

    def _varn(
        self, tiles: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dual-axis VarN if enabled, else identity scales (s_col=s_row=1).

        Returns (balanced, s_col[N,1,C], s_row[N,R,1]) matching the reference
        ``variance_normalize`` contract so the absorption math is unchanged.
        When VarN is off the tile passes through unbalanced and both sinkhorn
        scales are ones, so absorption folds only the per-row RTN scale/zero.
        """
        if self.use_varn:
            return common.variance_normalize(tiles, self.sinkhorn_iters)
        N, R, C = tiles.shape
        s_col = tiles.new_ones(N, 1, C)
        s_row = tiles.new_ones(N, R, 1)
        return tiles, s_col, s_row

    def _H(self, D: int, device: torch.device) -> torch.Tensor:
        key = (D, str(device))
        H = self._H_cache.get(key)
        if H is None:
            H = common.hadamard_matrix(D, device=device, dtype=torch.float32)
            self._H_cache[key] = H
        return H

    # ------------------------------------------------------------------ K --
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
        B, H, T, D = body.shape
        G = self.group_size
        if T % G != 0:
            raise ValueError(f"KVarN K body length {T} must be divisible by group {G}")
        nG = T // G
        Hmat = self._H(D, body.device)
        # Hadamard along head_dim, then build [N, D, G] tiles (channels x tokens).
        rot = self._maybe_rot(body.to(torch.float32), Hmat)        # [B,H,T,D]
        rot = rot.view(B, H, nG, G, D)                              # [B,H,nG,G,D]
        # tile_k = (K@H).T  -> [.., D, G]
        tiles = rot.permute(0, 1, 2, 4, 3).contiguous().view(-1, D, G)  # [N,D,G]
        balanced, s_col, s_row = self._varn(tiles)
        # s_col [N,1,G]=per-token, s_row [N,D,1]=per-channel
        code, rtn_scale, rtn_zp = _rtn_per_row(balanced, self.k_bits)   # row=channel
        s_chan = s_row                                              # [N,D,1]
        s_col_K = (s_chan * rtn_scale).squeeze(-1)                 # [N,D] absorbed scale
        zp_K = (s_chan * rtn_zp).squeeze(-1)                       # [N,D] absorbed zero
        s_row_K = s_col.squeeze(1)                                 # [N,G] per-token sinkhorn
        st["packed"] = common.pack_lowbit(code.to(torch.uint8), self.k_bits)  # [N,D,G/pack]
        st["s_col_K"] = s_col_K.to(torch.float16)
        st["zp_K"] = zp_K.to(torch.float16)
        st["s_row_K"] = s_row_K.to(torch.float16)
        st["B"], st["Hh"], st["T"], st["D"], st["G"], st["nG"] = B, H, T, D, G, nG
        return st

    def _dequant_K(self, st: Dict[str, Any], apply_inverse_rotation: bool = True) -> torch.Tensor:
        if "passthrough" in st:
            return self._join(st["sink"], st["passthrough"], st["residual"])
        if st["packed"] is None:
            empty = st["sink"][..., :0, :]
            return self._join(st["sink"], empty, st["residual"])
        bits = st["bits"]
        B, H, T, D, G, nG = st["B"], st["Hh"], st["T"], st["D"], st["G"], st["nG"]
        q = common.unpack_lowbit(st["packed"], bits, G).to(torch.float32)   # [N,D,G]
        s_col = st["s_col_K"].to(torch.float32).unsqueeze(-1)              # [N,D,1]
        zp = st["zp_K"].to(torch.float32).unsqueeze(-1)                    # [N,D,1]
        s_row = st["s_row_K"].to(torch.float32).unsqueeze(1)              # [N,1,G]
        Krot = (q * s_col + zp) * s_row                                   # [N,D,G] rotated frame
        # back to [B,H,T,D]: tile is [D,G] = channels x tokens -> transpose
        Krot = Krot.view(B, H, nG, D, G).permute(0, 1, 2, 4, 3).contiguous()  # [B,H,nG,G,D]
        Krot = Krot.view(B, H, T, D)
        if not apply_inverse_rotation:
            # Deployment dequant path: keep K in the ROTATED frame (the inverse
            # Hadamard is folded into the query side, since (Q@H)·(K@H)^T = Q·K^T),
            # so only the unpack + dual-scale arithmetic runs here. This is the
            # Fig.11-comparable elementwise dequant kernel.
            body_hat = Krot.to(st["dtype"])
            return self._join(st["sink"], body_hat, st["residual"])
        Hmat = self._H(D, Krot.device)
        body_hat = self._maybe_rot(Krot, Hmat).to(st["dtype"])           # inverse Hadamard
        return self._join(st["sink"], body_hat, st["residual"])

    # ------------------------------------------------------------------ V --
    def _quant_V(self, V: torch.Tensor) -> Dict[str, Any]:
        sink_s, body, res_s, n_sink, n_body, n_res = self._split(V)
        st: Dict[str, Any] = {
            "sink": sink_s, "residual": res_s,
            "n_sink": n_sink, "n_res": n_res, "n_body": n_body,
            "shape": tuple(V.shape), "dtype": V.dtype, "bits": self.v_bits,
        }
        if is_passthrough_bits(self.v_bits):
            st["passthrough"] = body
            st["packed"] = None
            return st
        if n_body == 0:
            st["packed"] = None
            return st
        B, H, T, D = body.shape
        G = self.group_size
        if T % G != 0:
            raise ValueError(f"KVarN V body length {T} must be divisible by group {G}")
        nG = T // G
        Hmat = self._H(D, body.device)
        rot = self._maybe_rot(body.to(torch.float32), Hmat)        # [B,H,T,D] = V@H
        # tile_v = V@H -> [group, D] tokens x channels
        tiles = rot.view(B, H, nG, G, D).contiguous().view(-1, G, D)  # [N,G,D]
        balanced, s_col, s_row = self._varn(tiles)
        # s_col [N,1,D]=per-channel, s_row [N,G,1]=per-token
        code, rtn_scale, rtn_zp = _rtn_per_row(balanced, self.v_bits)   # row=token
        s_tok = s_row                                              # [N,G,1]
        s_row_V = (s_tok * rtn_scale).squeeze(-1)                 # [N,G] absorbed scale
        zp_V = (s_tok * rtn_zp).squeeze(-1)                       # [N,G] absorbed zero
        s_col_V = s_col.squeeze(1)                                # [N,D] per-channel sinkhorn
        st["packed"] = common.pack_lowbit(code.to(torch.uint8), self.v_bits)  # [N,G,D/pack]
        st["s_col_V"] = s_col_V.to(torch.float16)
        st["s_row_V"] = s_row_V.to(torch.float16)
        st["zp_V"] = zp_V.to(torch.float16)
        st["B"], st["Hh"], st["T"], st["D"], st["G"], st["nG"] = B, H, T, D, G, nG
        return st

    def _dequant_V(self, st: Dict[str, Any], apply_inverse_rotation: bool = True) -> torch.Tensor:
        if "passthrough" in st:
            return self._join(st["sink"], st["passthrough"], st["residual"])
        if st["packed"] is None:
            empty = st["sink"][..., :0, :]
            return self._join(st["sink"], empty, st["residual"])
        bits = st["bits"]
        B, H, T, D, G, nG = st["B"], st["Hh"], st["T"], st["D"], st["G"], st["nG"]
        q = common.unpack_lowbit(st["packed"], bits, D).to(torch.float32)   # [N,G,D]
        s_row = st["s_row_V"].to(torch.float32).unsqueeze(-1)             # [N,G,1]
        zp = st["zp_V"].to(torch.float32).unsqueeze(-1)                   # [N,G,1]
        s_col = st["s_col_V"].to(torch.float32).unsqueeze(1)            # [N,1,D]
        Vrot = (q * s_row + zp) * s_col                                  # [N,G,D] rotated frame
        Vrot = Vrot.view(B, H, nG, G, D).contiguous().view(B, H, T, D)
        if not apply_inverse_rotation:
            # Deployment dequant path: skip the inverse Hadamard (see _dequant_K).
            body_hat = Vrot.to(st["dtype"])
            return self._join(st["sink"], body_hat, st["residual"])
        Hmat = self._H(D, Vrot.device)
        body_hat = self._maybe_rot(Vrot, Hmat).to(st["dtype"])          # inverse Hadamard
        return self._join(st["sink"], body_hat, st["residual"])

    # ------------------------------------------------------------------ API
    def quantize(self, K: torch.Tensor, V: torch.Tensor) -> Dict[str, Any]:
        return {"K": self._quant_K(K), "V": self._quant_V(V)}

    def dequantize(
        self, state: Dict[str, Any], apply_inverse_rotation: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct (K_hat, V_hat).

        ``apply_inverse_rotation`` (default True) reconstructs in the ORIGINAL
        frame by applying the inverse Hadamard, as the reconstruction-error
        experiments (exp1/exp3) require. Set False for the deployment dequant
        kernel (Fig.11): K/V are returned in the ROTATED frame -- only unpack +
        dual-scale arithmetic runs -- because the inverse Hadamard is folded into
        the query side, ``(Q@H)·(K@H)^T = Q·K^T``.
        """
        return (
            self._dequant_K(state["K"], apply_inverse_rotation=apply_inverse_rotation),
            self._dequant_V(state["V"], apply_inverse_rotation=apply_inverse_rotation),
        )

    def bits_per_element(self, K: torch.Tensor, V: torch.Tensor) -> float:
        # Per G-group: low-bit codes + two FP8 scales + one FP16 zero-point.
        # (Paper App.D accounting -> ~2.25 raw -> reported ~2.3 at 2-bit.)
        aux = 2 * common.aux_bits(1, self.group_size, 8.0) + common.aux_bits(
            1, self.group_size, 16.0
        )
        return 0.5 * ((self.k_bits + aux) + (self.v_bits + aux))
