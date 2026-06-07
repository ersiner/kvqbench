"""kvarn_bench.methods.fp16 — FP16 reference (identity passthrough).

Gold control arm. Round-trip MSE == 0 exactly; bits/element == 16.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from .base import Quantizer


class FP16Ref(Quantizer):
    """Identity quantizer: stores K, V verbatim, reconstructs exactly."""

    name = "fp16"
    fidelity = "faithful"  # exact identity; the lossless reference arm

    def quantize(self, K: torch.Tensor, V: torch.Tensor) -> Dict[str, Any]:
        return {
            "K": K,
            "V": V,
            "shape_K": tuple(K.shape),
            "shape_V": tuple(V.shape),
            "dtype": K.dtype,
        }

    def dequantize(self, state: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        return state["K"], state["V"]

    def bits_per_element(self, K: torch.Tensor, V: torch.Tensor) -> float:
        return 16.0
