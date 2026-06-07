"""kvqbench.experiments.kvarn_deepdive — optional KVarN component ablation.

NOT part of the neutral default suite (experiments 1-4). This module isolates
KVarN's two components -- the Hadamard rotation and dual-axis variance
normalization (VarN) -- to show what each contributes, using a stronger injected
K-outlier regime (``channel_gain=16``) than the neutral exp3 default. It is the
"deep dive" companion to the neutral exp3 outlier analysis: where exp3 sweeps all
registry methods on the shared synthetic defaults, this compares KVarN against
its own ablations on a regime tuned to surface the components.

Variants (all at 2-bit, group_size=128):
  kivi          -> KIVI                        (no rotation, no VarN)
  hadamard-only -> KVarN(use_varn=False)       (Hadamard + per-row RTN, no VarN)
  varn-only     -> KVarN(use_hadamard=False)   (VarN + per-row RTN, no rotation)
  kvarn-full    -> KVarN(use_hadamard=True, use_varn=True)

Run it via ``run_all.py --kvarn-deepdive`` (opt-in). The per-variant outlier
statistics reuse exp3's shared ``_method_outlier_stats`` so there is exactly one
implementation of the diagnostics.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

from .. import common, data
from ..methods import build, validate_methods
from ._runtime import (
    get_arg as _get,
    resolve_device as _resolve_device,
    seed_everything as _seed_everything,
)
from .exp3_outliers import _incoherence_stats, _method_outlier_stats

# Ablation variants, in report order. drift-guard the registry names they use.
_VARIANTS: List[str] = ["kivi", "hadamard-only", "varn-only", "kvarn-full"]
validate_methods(["kivi", "kvarn"])


def _build_variant(name: str, k_bits: int, v_bits: int, group_size: int,
                   sinkhorn_iters: int):
    """Instantiate the quantizer for an ablation variant."""
    if name == "kivi":
        return build("kivi", k_bits=k_bits, v_bits=v_bits, group_size=group_size)
    flags = {
        "hadamard-only": dict(use_hadamard=True, use_varn=False),
        "varn-only": dict(use_hadamard=False, use_varn=True),
        "kvarn-full": dict(use_hadamard=True, use_varn=True),
    }
    if name in flags:
        return build(
            "kvarn", k_bits=k_bits, v_bits=v_bits, group_size=group_size,
            sinkhorn_iters=sinkhorn_iters, **flags[name],
        )
    raise ValueError(f"unknown variant {name!r}")


def run(args: Any = None, device: Optional[Any] = None) -> Dict[str, Any]:
    """Run the KVarN component ablation (optional deep dive).

    Honors the same shape/seed args as exp3 plus ``channel_gain`` (default 16.0)
    and ``outlier_channels`` (default 4) -- the stronger-outlier regime that makes
    the component contributions visible. Returns a JSON-serializable dict mirroring
    exp3's structure (per-variant stats + incoherence), keyed by ablation variant.
    """
    smoke = bool(_get(args, "smoke", False))
    real = bool(_get(args, "real", False))
    seed = int(_get(args, "seed", 0))
    group_size = int(_get(args, "group_size", 128))
    k_bits = int(_get(args, "k_bits", 2))
    v_bits = int(_get(args, "v_bits", 2))
    sinkhorn_iters = int(_get(args, "sinkhorn_iters", 16))
    hist_bins = int(_get(args, "hist_bins", 64 if smoke else 128))
    joint_bins = int(_get(args, "joint_bins", 24 if smoke else 48))
    model_id = _get(args, "model_id", "Qwen/Qwen3-4B")
    # Stronger injected K-outlier regime than the neutral exp3 default (which uses
    # the shared make_synthetic_kv defaults). This is what surfaces the component
    # contributions: Hadamard fixes channel outliers, VarN fixes per-token
    # magnitude. Tunable via channel_gain / outlier_channels.
    channel_gain = float(_get(args, "channel_gain", 16.0))
    outlier_channels = int(_get(args, "outlier_channels", 4))

    if smoke:
        B, Hkv, T, D = 1, 2, group_size * 2, 128
        n_seeds = int(_get(args, "n_seeds", 2))
    else:
        B = int(_get(args, "B", 1))
        Hkv = int(_get(args, "Hkv", 8))
        T = int(_get(args, "T", 2048))
        D = int(_get(args, "D", 128))
        n_seeds = int(_get(args, "n_seeds", 8))

    dev = _resolve_device(device)
    dtype = torch.float16
    _seed_everything(seed)

    notes: List[str] = []
    seeds: List[int]
    sources: List[Tuple[torch.Tensor, torch.Tensor]] = []
    data_source: str
    if real:
        try:
            K, V = data.capture_real_kv(
                model_id=model_id, seqlen=T, device=dev, dtype=dtype, seed=seed
            )
            Treal = (K.shape[-2] // group_size) * group_size
            if Treal == 0:
                raise RuntimeError(
                    f"captured seqlen {K.shape[-2]} < group_size {group_size}"
                )
            K = K[..., :Treal, :].contiguous()
            V = V[..., :Treal, :].contiguous()
            sources = [(K, V)]
            seeds = [seed]
            data_source = f"real:{model_id}"
        except Exception as exc:  # graceful degrade to synthetic
            notes.append(f"capture_real_kv failed ({exc!r}); fell back to synthetic.")
            real = False
    if not real:
        seeds = [seed + i for i in range(n_seeds)]
        for s in seeds:
            K, V = data.make_synthetic_kv(
                B=B, Hkv=Hkv, T=T, D=D, seed=s,
                outlier_channels=outlier_channels, channel_gain=channel_gain,
                device=dev, dtype=dtype,
            )
            sources.append((K, V))
        data_source = "synthetic"

    # incoherence pre/post Hadamard (a data property; computed once on source 0)
    K0, V0 = sources[0]
    Hmat = common.hadamard_matrix(K0.shape[-1], device=K0.device, dtype=torch.float32)
    incoherence = {
        "K_before_hadamard": _incoherence_stats(K0),
        "K_after_hadamard": _incoherence_stats(common.apply_hadamard(K0, Hmat)),
        "V_before_hadamard": _incoherence_stats(V0),
        "V_after_hadamard": _incoherence_stats(common.apply_hadamard(V0, Hmat)),
    }

    # per-variant ablation (reuses exp3's shared diagnostic helper)
    variants_out: Dict[str, Any] = {}
    for vname in _VARIANTS:
        quant = _build_variant(vname, k_bits, v_bits, group_size, sinkhorn_iters)
        variants_out[vname] = _method_outlier_stats(quant, sources, hist_bins, joint_bins)

    return {
        "experiment": "kvarn_deepdive",
        "description": "KVarN component ablation (Hadamard / VarN) on a stronger "
                       "injected-outlier regime; opt-in, not the neutral suite.",
        "config": {
            "smoke": smoke,
            "data_source": data_source,
            "model_id": model_id if data_source.startswith("real") else None,
            "seed": seed,
            "seeds": seeds,
            "n_seeds": len(seeds),
            "group_size": group_size,
            "k_bits": k_bits,
            "v_bits": v_bits,
            "channel_gain": channel_gain if data_source == "synthetic" else None,
            "outlier_channels": outlier_channels if data_source == "synthetic" else None,
            "sinkhorn_iters": sinkhorn_iters,
            "hist_bins": hist_bins,
            "joint_bins": joint_bins,
            "device": str(dev),
            "dtype": str(dtype),
        },
        "variants": list(_VARIANTS),
        "stats": variants_out,
        "incoherence_pre_post_hadamard": incoherence,
        "notes": notes,
    }
