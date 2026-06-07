"""kvqbench.methods — quantizer registry.

REGISTRY maps short name -> Quantizer class. Use :func:`build` to instantiate by
name, :func:`list_methods` to enumerate available ids, and
:func:`method_fidelity` / :func:`method_deltas` to introspect how faithfully each
implementation tracks its published method.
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
from .polarquant import PolarQuant
from .turboquant import TurboQuant
from .kitty import Kitty

REGISTRY: Dict[str, Type[Quantizer]] = {
    FP16Ref.name: FP16Ref,           # 'fp16'
    RTNPerTensor.name: RTNPerTensor,  # 'rtn_tensor'
    RTNPerToken.name: RTNPerToken,    # 'rtn_token'
    RTNPerChannel.name: RTNPerChannel,  # 'rtn_channel'
    KIVI.name: KIVI,                 # 'kivi'
    QuaRot.name: QuaRot,             # 'quarot'
    KVQuant.name: KVQuant,           # 'kvquant'
    KVarN.name: KVarN,               # 'kvarn'
    PolarQuant.name: PolarQuant,     # 'polarquant'
    TurboQuant.name: TurboQuant,     # 'turboquant'
    Kitty.name: Kitty,               # 'kitty'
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


def method_fidelity(name: str) -> str:
    """Return the fidelity tag of ``name`` (``"faithful"`` or ``"approximate"``).

    Reads the class attribute via REGISTRY -- never instantiates the quantizer.
    """
    validate_methods([name])
    return REGISTRY[name].fidelity


def method_deltas(name: str) -> Dict[str, str]:
    """Return ``name``'s divergence notes (empty dict for faithful methods).

    Reads the class attribute via REGISTRY -- never instantiates the quantizer.
    """
    validate_methods([name])
    return dict(REGISTRY[name].deltas)


__all__ = [
    "Quantizer",
    "REGISTRY",
    "build",
    "list_methods",
    "validate_methods",
    "method_fidelity",
    "method_deltas",
    "FP16Ref",
    "RTNPerTensor",
    "RTNPerToken",
    "RTNPerChannel",
    "KIVI",
    "QuaRot",
    "KVQuant",
    "KVarN",
    "PolarQuant",
    "TurboQuant",
    "Kitty",
]
