"""kvarn_bench.methods — quantizer registry.

REGISTRY maps short name -> Quantizer class. Use :func:`build` to instantiate by
name and :func:`list_methods` to enumerate available ids.
"""

from __future__ import annotations

from typing import Any, Dict, List, Type

from .base import Quantizer
from .fp16 import FP16Ref
from .rtn import RTNPerTensor, RTNPerToken, RTNPerChannel
from .kivi import KIVI
from .quarot import QuaRot
from .kvquant import KVQuant
from .kvarn import KVarN

REGISTRY: Dict[str, Type[Quantizer]] = {
    FP16Ref.name: FP16Ref,           # 'fp16'
    RTNPerTensor.name: RTNPerTensor,  # 'rtn_tensor'
    RTNPerToken.name: RTNPerToken,    # 'rtn_token'
    RTNPerChannel.name: RTNPerChannel,  # 'rtn_channel'
    KIVI.name: KIVI,                 # 'kivi'
    QuaRot.name: QuaRot,             # 'quarot'
    KVQuant.name: KVQuant,           # 'kvquant'
    KVarN.name: KVarN,               # 'kvarn'
}


def build(name: str, **cfg: Any) -> Quantizer:
    """Instantiate the quantizer registered under ``name`` with ``**cfg``.

    Example: ``build('kivi', k_bits=2, v_bits=2, group_size=32)``.
    """
    if name not in REGISTRY:
        raise KeyError(f"Unknown method {name!r}. Available: {list_methods()}")
    return REGISTRY[name](**cfg)


def list_methods() -> List[str]:
    """Sorted list of registered method names."""
    return sorted(REGISTRY.keys())


def validate_methods(names: List[str]) -> List[str]:
    """Validate that every name in ``names`` is a registered method.

    REGISTRY is the single source of truth for method *validity*. Raises a clear
    ``ValueError`` listing the offending names (and the known set) if any name is
    not registered; otherwise returns ``names`` unchanged.
    """
    bad = [n for n in names if n not in REGISTRY]
    if bad:
        raise ValueError(f"unknown method(s): {bad}; known: {sorted(REGISTRY)}")
    return names


__all__ = [
    "Quantizer",
    "REGISTRY",
    "build",
    "list_methods",
    "validate_methods",
    "FP16Ref",
    "RTNPerTensor",
    "RTNPerToken",
    "RTNPerChannel",
    "KIVI",
    "QuaRot",
    "KVQuant",
    "KVarN",
]
