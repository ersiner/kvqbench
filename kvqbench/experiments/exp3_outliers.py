"""kvqbench.experiments.exp3_outliers — Experiment 3.

Token-scale outlier analysis (magnitude vs direction; channel-outlier joint
density), computed symmetrically for every registry method.

Protocol:
  1. Take K (and V) tiles -- real Qwen3-4B KV preferred, synthetic fallback (the
     synthetic generator reproduces heavy-tailed per-token norms + persistent K
     outlier channels, using the SHARED data defaults -- no tuned regime).
  2. For each registry method (honoring --methods; default all) at 2-bit, run a
     quantize->dequantize round trip.
  3. Per-token magnitude difference d_t = ||quant(K_t)||^2 - ||K_t||^2: density
     stats (std, kurtosis, quantiles, central IQR).
  4. Joint 2D density: ||K_dq||_2 (y) vs ||K||_2 (x), both log; off-diagonal mass
     measured as mean |log(||K_dq||) - log(||K||)|.
  5. Error decomposition: fraction of top-k% largest E_T attributable to E_M
     (magnitude) at k in {0.1,1,5,10,50}%.
  6. Channel-outlier structure pre/post Hadamard: per-channel max-abs/RMS ratio
     (incoherence proxy) BEFORE vs AFTER rotation (a data property; method-independent).

The KVarN-component ablation (KIVI vs Hadamard-only vs VarN-only vs full KVarN,
at a stronger injected-outlier regime) lives in the optional
``kvqbench/experiments/kvarn_deepdive.py`` module, not here.

The module is pure analysis: ``run(args, device) -> dict`` returns a
JSON-serializable result and writes nothing (the harness persists it). All
randomness is explicitly seeded. A ``smoke`` flag selects tiny shapes.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch

from .. import common, data
from ..methods import REGISTRY, build, validate_methods
from ._runtime import (
    get_arg as _get,
    resolve_device as _resolve_device,
    seed_everything as _seed_everything,
)

# Top quantiles for the E_M/E_T decomposition (SPEC: 0.1, 1, 5, 10, 50 %).
_QUANTILES: Tuple[float, ...] = (0.001, 0.01, 0.05, 0.10, 0.50)


# ---------------------------------------------------------------------------
# small statistics helpers (all fp32, vectorized; no python loops over tokens)
# ---------------------------------------------------------------------------
def _density_stats(x: torch.Tensor) -> Dict[str, Any]:
    """Distribution summary of a 1-D tensor: mean/std/skew/(excess)kurtosis +
    quantiles. Kurtosis is the heavy-tail diagnostic the paper relies on."""
    xf = x.reshape(-1).to(torch.float32)
    n = xf.numel()
    mean = xf.mean()
    centered = xf - mean
    var = (centered * centered).mean()
    std = var.clamp_min(0).sqrt()
    eps = 1e-12
    z = centered / std.clamp_min(eps)
    skew = (z ** 3).mean()
    # excess kurtosis (Fisher): normal -> 0, heavy tails -> large positive
    kurt = (z ** 4).mean() - 3.0
    qs = torch.tensor(
        [0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999],
        dtype=torch.float32, device=xf.device,
    )
    quants = torch.quantile(xf, qs)
    return {
        "n": int(n),
        "mean": float(mean.item()),
        "std": float(std.item()),
        "abs_mean": float(xf.abs().mean().item()),
        "skewness": float(skew.item()),
        "excess_kurtosis": float(kurt.item()),
        "min": float(xf.min().item()),
        "max": float(xf.max().item()),
        "quantiles": {
            f"{float(q):.3f}": float(v.item())
            for q, v in zip(qs.tolist(), quants)
        },
    }


def _histogram(x: torch.Tensor, bins: int, lo: Optional[float] = None,
               hi: Optional[float] = None) -> Dict[str, Any]:
    """1-D histogram -> {bin_edges:[bins+1], counts:[bins]} (JSON lists)."""
    xf = x.reshape(-1).to(torch.float32)
    if lo is None:
        lo = float(xf.min().item())
    if hi is None:
        hi = float(xf.max().item())
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        hi = lo + 1.0
    hist = torch.histc(xf, bins=bins, min=lo, max=hi)
    edges = torch.linspace(lo, hi, bins + 1)
    return {
        "bin_edges": [float(e) for e in edges.tolist()],
        "counts": [int(c) for c in hist.to(torch.int64).tolist()],
        "range": [lo, hi],
    }


def _incoherence_stats(X: torch.Tensor) -> Dict[str, Any]:
    """Channel-outlier / incoherence diagnostics for a [..., T, D] tensor.

    The SPEC asks for the "per-channel max-abs/RMS ratio (incoherence mu proxy)
    before vs after Hadamard". Three complementary views are reported because the
    persistent K outlier-channel structure lives in the SPREAD ACROSS channels,
    which is exactly what an orthonormal Hadamard rotation flattens:

      * ``per_channel_maxabs_rms``: per-channel ``max_t|X_c| / RMS_t(X_c)``
        (within-channel token spikiness; reported as mean/max/median + vector).
        This is the literal reading and is *not* much reduced by Hadamard --
        within-channel token-magnitude spikiness is the E_M problem VarN fixes.
      * ``cross_channel_rms_spread``: ``max_c RMS_c / mean_c RMS_c`` -- how much a
        single (outlier) channel dominates the others. Collapses toward 1 after
        Hadamard (the persistent-outlier-channel signal).
      * ``global_maxabs_rms``: ``max|X| / RMS(X)`` over the whole tile -- the
        standard QuaRot incoherence (mu) proxy. Drops substantially after the
        rotation spreads outliers across channels.
    """
    xf = X.to(torch.float32)
    D = xf.shape[-1]
    flat = xf.reshape(-1, D)                              # [N_tokens, D]
    maxabs_c = flat.abs().amax(dim=0)                    # [D]
    rms_c = (flat * flat).mean(dim=0).clamp_min(1e-20).sqrt()  # [D]
    per_chan_ratio = maxabs_c / rms_c                     # [D]
    all_rms = (flat * flat).mean().clamp_min(1e-20).sqrt()
    return {
        "per_channel_maxabs_rms": {
            "mean": float(per_chan_ratio.mean().item()),
            "max": float(per_chan_ratio.amax().item()),
            "median": float(per_chan_ratio.median().item()),
            "per_channel": [float(v) for v in per_chan_ratio.tolist()],
        },
        "cross_channel_rms_spread": float(
            (rms_c.amax() / rms_c.mean().clamp_min(1e-20)).item()
        ),
        "global_maxabs_rms": float((flat.abs().amax() / all_rms).item()),
    }


def _joint_offdiag_mass(norm_ref: torch.Tensor, norm_dq: torch.Tensor,
                        eps: float = 1e-12) -> float:
    """Off-diagonal mass in the (||X||, ||X_dq||) joint density:
    mean |log(||X_dq||) - log(||X||)|. Zero == every token's magnitude
    perfectly preserved (hugs the y=x diagonal)."""
    lr = torch.log(norm_ref.reshape(-1).to(torch.float32).clamp_min(eps))
    ld = torch.log(norm_dq.reshape(-1).to(torch.float32).clamp_min(eps))
    return float((ld - lr).abs().mean().item())


def _joint_density_2d(norm_ref: torch.Tensor, norm_dq: torch.Tensor,
                      bins: int, eps: float = 1e-12) -> Dict[str, Any]:
    """2-D log-log histogram of (||X|| on x, ||X_dq|| on y) for the Fig.8 plot.

    Returns shared log-space bin edges plus a [bins,bins] count matrix
    (row index = x = ||X||, col index = y = ||X_dq||)."""
    lr = torch.log(norm_ref.reshape(-1).to(torch.float32).clamp_min(eps))
    ld = torch.log(norm_dq.reshape(-1).to(torch.float32).clamp_min(eps))
    lo = float(torch.minimum(lr.min(), ld.min()).item())
    hi = float(torch.maximum(lr.max(), ld.max()).item())
    if hi <= lo:
        hi = lo + 1.0
    edges = torch.linspace(lo, hi, bins + 1)
    # bucket indices in [0, bins-1]
    span = (hi - lo) if (hi - lo) > 0 else 1.0
    xi = ((lr - lo) / span * bins).clamp(0, bins - 1).to(torch.int64)
    yi = ((ld - lo) / span * bins).clamp(0, bins - 1).to(torch.int64)
    flat_idx = xi * bins + yi
    counts = torch.zeros(bins * bins, dtype=torch.int64, device=lr.device)
    counts.scatter_add_(0, flat_idx, torch.ones_like(flat_idx))
    mat = counts.view(bins, bins)
    return {
        "log_bin_edges": [float(e) for e in edges.tolist()],
        "counts": [[int(c) for c in row.tolist()] for row in mat],
        "axes": "rows=log||X||, cols=log||X_dq||",
    }


# ---------------------------------------------------------------------------
# K-vs-V top-error split
# ---------------------------------------------------------------------------
def _topk_in_k_fraction(
    E_T_K: torch.Tensor, E_T_V: torch.Tensor, frac: float = 0.05
) -> Dict[str, float]:
    """Fraction of the top-``frac`` largest per-token errors (pooled over K & V)
    that lie in K. The paper claims >98% of top-5% errors are in K."""
    ek = E_T_K.reshape(-1).to(torch.float32)
    ev = E_T_V.reshape(-1).to(torch.float32)
    pooled = torch.cat([ek, ev], dim=0)
    n = pooled.numel()
    k = max(1, int(math.ceil(frac * n)))
    # source label: 1 for K, 0 for V
    label = torch.cat([torch.ones_like(ek), torch.zeros_like(ev)], dim=0)
    order = torch.argsort(pooled, descending=True)
    top_labels = label[order][:k]
    in_k = float(top_labels.sum().item())
    # also report the share of total top-k error mass that sits in K
    top_err = pooled[order][:k]
    mass_k = float((top_err * top_labels).sum().item())
    mass_tot = float(top_err.sum().clamp_min(1e-30).item())
    return {
        "frac": frac,
        "n_top": int(k),
        "count_fraction_in_K": in_k / k,
        "error_mass_fraction_in_K": mass_k / mass_tot,
    }


# ---------------------------------------------------------------------------
# per-quantizer outlier statistics (shared by exp3 and the kvarn deep-dive)
# ---------------------------------------------------------------------------
def _method_outlier_stats(
    quant: Any,
    sources: List[Tuple[torch.Tensor, torch.Tensor]],
    hist_bins: int,
    joint_bins: int,
) -> Dict[str, Any]:
    """Round-trip ``quant`` over ``sources`` and pool the per-token outlier stats.

    Method-agnostic: works for any Quantizer. Returns the per-method block
    ``{K, V, topk_error_split, diagnostics}`` -- the structure exp3 reports per
    registry method and the kvarn deep-dive reports per ablation variant.
    """
    d_t_K_pool: List[torch.Tensor] = []
    d_t_V_pool: List[torch.Tensor] = []
    nref_K_pool: List[torch.Tensor] = []
    ndq_K_pool: List[torch.Tensor] = []
    nref_V_pool: List[torch.Tensor] = []
    ndq_V_pool: List[torch.Tensor] = []
    EM_K_pool: List[torch.Tensor] = []
    ET_K_pool: List[torch.Tensor] = []
    EM_V_pool: List[torch.Tensor] = []
    ET_V_pool: List[torch.Tensor] = []

    for (K, V) in sources:
        K_hat, V_hat = quant.quantize_dequantize(K, V)
        Kf, Khf = K.to(torch.float32), K_hat.to(torch.float32)
        Vf, Vhf = V.to(torch.float32), V_hat.to(torch.float32)

        nrK = torch.linalg.vector_norm(Kf, dim=-1)
        ndK = torch.linalg.vector_norm(Khf, dim=-1)
        nrV = torch.linalg.vector_norm(Vf, dim=-1)
        ndV = torch.linalg.vector_norm(Vhf, dim=-1)
        d_t_K_pool.append((ndK ** 2 - nrK ** 2).reshape(-1))
        d_t_V_pool.append((ndV ** 2 - nrV ** 2).reshape(-1))
        nref_K_pool.append(nrK.reshape(-1))
        ndq_K_pool.append(ndK.reshape(-1))
        nref_V_pool.append(nrV.reshape(-1))
        ndq_V_pool.append(ndV.reshape(-1))

        EMK, _, ETK = common.mag_dir_decompose(Kf, Khf)
        EMV, _, ETV = common.mag_dir_decompose(Vf, Vhf)
        EM_K_pool.append(EMK.reshape(-1)); ET_K_pool.append(ETK.reshape(-1))
        EM_V_pool.append(EMV.reshape(-1)); ET_V_pool.append(ETV.reshape(-1))

    d_t_K = torch.cat(d_t_K_pool); d_t_V = torch.cat(d_t_V_pool)
    nref_K = torch.cat(nref_K_pool); ndq_K = torch.cat(ndq_K_pool)
    nref_V = torch.cat(nref_V_pool); ndq_V = torch.cat(ndq_V_pool)
    EM_K = torch.cat(EM_K_pool); ET_K = torch.cat(ET_K_pool)
    EM_V = torch.cat(EM_V_pool); ET_V = torch.cat(ET_V_pool)

    D = int(sources[0][0].shape[-1])
    rel_d_t_K = d_t_K / (nref_K ** 2).clamp_min(1e-12)
    rel_d_t_V = d_t_V / (nref_V ** 2).clamp_min(1e-12)

    em_frac_K = common.em_fraction_at_quantiles(EM_K, ET_K, _QUANTILES)
    em_frac_V = common.em_fraction_at_quantiles(EM_V, ET_V, _QUANTILES)

    K_stats = {
        "magnitude_diff_stats": _density_stats(d_t_K),
        "magnitude_diff_hist": _histogram(d_t_K, hist_bins),
        "rel_magnitude_diff_stats": _density_stats(rel_d_t_K),
        "joint_offdiag_mass": _joint_offdiag_mass(nref_K, ndq_K),
        "joint_density_2d": _joint_density_2d(nref_K, ndq_K, joint_bins),
        "em_fraction_at_quantiles": {f"{k:.3f}": v for k, v in em_frac_K.items()},
        "E_M_total": float(EM_K.sum().item()),
        "E_T_total": float(ET_K.sum().item()),
        # mean per-token squared error == elementwise MSE * D, kept as the
        # method's reconstruction-error scalar for the K tensor.
        "mse": float((ET_K.mean() / float(D)).item()),
    }
    V_stats = {
        "magnitude_diff_stats": _density_stats(d_t_V),
        "magnitude_diff_hist": _histogram(d_t_V, hist_bins),
        "rel_magnitude_diff_stats": _density_stats(rel_d_t_V),
        "joint_offdiag_mass": _joint_offdiag_mass(nref_V, ndq_V),
        "joint_density_2d": _joint_density_2d(nref_V, ndq_V, joint_bins),
        "em_fraction_at_quantiles": {f"{k:.3f}": v for k, v in em_frac_V.items()},
        "E_M_total": float(EM_V.sum().item()),
        "E_T_total": float(ET_V.sum().item()),
        "mse": float((ET_V.mean() / float(D)).item()),
    }

    topk = _topk_in_k_fraction(ET_K, ET_V, frac=0.05)
    em_top5_K = float(em_frac_K[0.05])
    kq = K_stats["magnitude_diff_stats"]["quantiles"]
    k_iqr = float(kq["0.750"]) - float(kq["0.250"])
    return {
        "K": K_stats,
        "V": V_stats,
        "topk_error_split": topk,
        "diagnostics": {
            # Per-method outlier diagnostics. The IQR (central spread of the
            # per-token magnitude diff) is a robust "centered at 0" signal --
            # immune to the shared heavy upper tail that inflates std/kurtosis.
            "K_magnitude_diff_iqr": k_iqr,
            "K_joint_offdiag_mass": K_stats["joint_offdiag_mass"],
            "K_em_fraction_top5pct": em_top5_K,
            "top5pct_count_fraction_in_K": topk["count_fraction_in_K"],
        },
    }


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def run(args: Any = None, device: Optional[Any] = None) -> Dict[str, Any]:
    """Run Experiment 3 (token-scale outlier analysis).

    Args (read from ``args`` via attribute or dict access, all optional):
        smoke (bool):        tiny shapes for a fast smoke test.
        real (bool):         use ``data.capture_real_kv`` instead of synthetic;
                             falls back to synthetic with a recorded note on
                             failure.
        seed (int):          master seed (default 0).
        n_seeds (int):       number of synthetic seeds to aggregate over
                             (default 8; the magnitude-diff / decomposition stats
                             are pooled across seeds). Real mode uses 1.
        B, Hkv, T, D (int):  synthetic tensor shape (defaults 1, 8, 2048, 128).
        group_size (int):    quantization group (default 128; must divide T).
        k_bits, v_bits (int):bit-width (default 2).
        methods (list):      registry method names to sweep (default: all). The
                             outlier diagnostics are computed per method.
        sinkhorn_iters (int):VarN iterations for KVarN (default 16).
        hist_bins (int):     1-D histogram bins (default 128).
        joint_bins (int):    2-D joint-density bins per axis (default 48).
        model_id (str):      HF model id for real capture.

    Returns:
        JSON-serializable dict: per-method stats table + histogram data +
        per-channel max/RMS pre/post Hadamard + per-method outlier diagnostics.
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
    # Symmetric sweep over all registry methods (honor --methods; default all).
    # exp3 uses the SHARED synthetic data defaults -- no method-favoring tuned
    # outlier regime is baked into the neutral benchmark. The KVarN-component
    # ablation at a stronger channel_gain lives in the optional kvarn_deepdive
    # module (kvqbench/experiments/kvarn_deepdive.py).
    methods = list(_get(args, "methods", list(REGISTRY.keys())))
    validate_methods(methods)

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

    # global seeding (numpy not used; torch RNG + per-source generators in data.py)
    _seed_everything(seed)

    # ----------------------------------------------------------------- data --
    notes: List[str] = []
    seeds: List[int]
    sources: List[Tuple[torch.Tensor, torch.Tensor]] = []
    data_source: str
    if real:
        try:
            K, V = data.capture_real_kv(
                model_id=model_id, seqlen=T, device=dev, dtype=dtype, seed=seed
            )
            # real capture returns [num_layers(*B), Hkv, T, D]; trim T to a
            # multiple of group_size so the K/V tile paths are valid.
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
            notes.append(
                f"capture_real_kv failed ({exc!r}); fell back to synthetic."
            )
            real = False
    if not real:
        seeds = [seed + i for i in range(n_seeds)]
        for s in seeds:
            K, V = data.make_synthetic_kv(
                B=B, Hkv=Hkv, T=T, D=D, seed=s, device=dev, dtype=dtype
            )
            sources.append((K, V))
        data_source = "synthetic"

    # --------------------------------------- per-channel incoherence (K) -----
    # Computed once on the first source (structure is persistent across seeds).
    K0, V0 = sources[0]
    Hmat = common.hadamard_matrix(K0.shape[-1], device=K0.device, dtype=torch.float32)
    incoherence = {
        "K_before_hadamard": _incoherence_stats(K0),
        "K_after_hadamard": _incoherence_stats(common.apply_hadamard(K0, Hmat)),
        "V_before_hadamard": _incoherence_stats(V0),
        "V_after_hadamard": _incoherence_stats(common.apply_hadamard(V0, Hmat)),
    }
    # Hadamard's job is to flatten the persistent K outlier-channel structure:
    # report reduction factors for the cross-channel spread (the outlier-channel
    # signal) and the global mu proxy. >1 means Hadamard improved incoherence.
    inc_reduction = {
        "K_cross_channel_rms_spread": (
            incoherence["K_before_hadamard"]["cross_channel_rms_spread"]
            / max(incoherence["K_after_hadamard"]["cross_channel_rms_spread"], 1e-12)
        ),
        "K_global_maxabs_rms": (
            incoherence["K_before_hadamard"]["global_maxabs_rms"]
            / max(incoherence["K_after_hadamard"]["global_maxabs_rms"], 1e-12)
        ),
        "K_per_channel_maxabs_rms_mean": (
            incoherence["K_before_hadamard"]["per_channel_maxabs_rms"]["mean"]
            / max(incoherence["K_after_hadamard"]["per_channel_maxabs_rms"]["mean"], 1e-12)
        ),
    }

    # ------------------------------------------------------- per-method sweep --
    # Each registry method gets the same outlier diagnostics, pooled across seeds.
    # A method whose group/divisibility constraints make this shape infeasible is
    # recorded as skipped rather than crashing the symmetric sweep.
    methods_out: Dict[str, Any] = {}
    for m in methods:
        try:
            quant = build(
                m, k_bits=k_bits, v_bits=v_bits, group_size=group_size,
                sinkhorn_iters=sinkhorn_iters,
            )
            methods_out[m] = _method_outlier_stats(
                quant, sources, hist_bins, joint_bins
            )
        except (ValueError, RuntimeError) as exc:
            methods_out[m] = {"skipped": f"{type(exc).__name__}: {exc}"}

    return {
        "experiment": "exp3_outliers",
        "description": "Token-scale outlier analysis (magnitude vs direction; "
                       "channel-outlier joint density).",
        "config": {
            "smoke": smoke,
            "data_source": data_source,
            "model_id": model_id if data_source.startswith("real") else None,
            "seed": seed,
            "seeds": seeds,
            "n_seeds": len(seeds),
            "shape": {"B": B, "Hkv": Hkv, "T": T, "D": D} if not data_source.startswith("real") else {
                "layers_x_B": int(sources[0][0].shape[0]),
                "Hkv": int(sources[0][0].shape[1]),
                "T": int(sources[0][0].shape[2]),
                "D": int(sources[0][0].shape[3]),
            },
            "group_size": group_size,
            "k_bits": k_bits,
            "v_bits": v_bits,
            "methods": methods,
            "synthetic_data": "shared make_synthetic_kv defaults (no tuned outlier regime)",
            "sinkhorn_iters": sinkhorn_iters,
            "hist_bins": hist_bins,
            "joint_bins": joint_bins,
            "quantiles": list(_QUANTILES),
            "device": str(dev),
            "dtype": str(dtype),
        },
        "methods": methods,
        "stats": methods_out,
        "incoherence_pre_post_hadamard": incoherence,
        "incoherence_reduction_factors_K": inc_reduction,
        "notes": notes,
    }
