"""kvqbench.experiments.exp1_reconstruction — Experiment 1.

Per-tensor reconstruction error vs bit-width (SPEC experiments[0]).

Protocol
--------
For each method and each bit-width ``b in {2,3,4,8,16}`` run a quantize ->
dequantize round trip on K and V (independently accounted) and compute, over the
dense (non-sink / non-residual) region only:

  * ``MSE(fp16, variant)`` for K and V separately (and combined);
  * per-channel and per-token relative L2 (mean over the dense region);
  * the per-token magnitude / direction decomposition
    ``E_M = (||K|| - ||K_dq||)^2``, ``E_D = 2||K||||K_dq||(1-cos)``,
    ``E_T = ||K - K_dq||^2 = E_M + E_D``;
  * the ``E_M / E_T`` fraction at top error quantiles {0.1, 1, 5, 10, 50}%;
  * the K-vs-V error split (fraction of top-5% E_T tokens that live in K).

Granularity / region handling follows the shared three-region layout: ``sink``
fp16 + quantized body + ``residual`` fp16 (defaults 0/0 for pure reconstruction).
KIVI is run at BOTH G=32 (its native default) and G=128 (KVarN-matched) as two
separate grid rows. Rotation methods (QuaRot, KVarN) reconstruct in the original
frame (inverse Hadamard already applied inside ``dequantize``), so all error
metrics compare in the original frame.

Everything is seeded; results are averaged over ``n_seeds`` synthetic draws
(``>=8`` by spec; ``smoke`` shrinks shapes and seed count). With ``args.real`` an
additional pass is run over real captured K/V (graceful skip if unavailable).

Public entry point::

    run(args, device) -> dict   # JSON-serializable; writes nothing itself.

The returned dict carries the full method x bit-width grid plus a short
``data_quality`` block of method-agnostic sanity flags (MSE monotonic in
bit-width; fp16 / 16-bit round trip ~ 0). Per-method comparison is left to the
harness leaderboard.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch

from .. import common, data
from ..methods import build, validate_methods
from ._runtime import (
    get_arg as _get,
    resolve_device as _resolve_device,
    seed_everything as _seed_everything,
)


# ---------------------------------------------------------------------------
# Defaults / config
# ---------------------------------------------------------------------------
BIT_WIDTHS: Tuple[int, ...] = (2, 3, 4, 8, 16)
QUANTILES: Tuple[float, ...] = (0.001, 0.01, 0.05, 0.10, 0.50)

# (registry name, row label, extra ctor kwargs). KIVI appears twice (G=32, G=128).
# Bit-width is injected per sweep step (k_bits == v_bits == b for the grid).
METHOD_ROWS: Tuple[Tuple[str, str, Dict[str, Any]], ...] = (
    ("fp16", "fp16", {}),
    ("rtn_tensor", "rtn_tensor", {}),
    ("rtn_token", "rtn_token", {}),
    ("rtn_channel", "rtn_channel", {}),
    ("kivi", "kivi_g32", {"group_size": 32}),
    ("kivi", "kivi_g128", {"group_size": 128}),
    ("quarot", "quarot", {}),
    ("kvquant", "kvquant", {}),
    ("kvarn", "kvarn", {}),
    ("polarquant", "polarquant", {}),
    ("turboquant", "turboquant", {}),
    ("kitty", "kitty", {}),
)


def _trim_body_to_multiple(
    X: torch.Tensor, sink: int, residual: int, multiple: int = 128
) -> torch.Tensor:
    """Trim ``X`` along T so the dense body length is a multiple of ``multiple``.

    Keeps the first ``sink`` tokens and the last ``residual`` tokens intact and
    drops the smallest tail of the body so ``(T' - sink - residual) % multiple
    == 0`` — required by the grouped K-path (KIVI/KVarN) on real captures whose
    sequence length is not 128-aligned. No-op when already aligned.
    """
    T = X.shape[-2]
    usable = max(0, T - sink - residual)
    keep = usable - (usable % multiple)
    if keep == usable:
        return X
    end = sink + keep
    head = X[..., :end, :]
    if residual > 0:
        tail = X[..., T - residual:, :]
        return torch.cat([head, tail], dim=-2)
    return head


# ---------------------------------------------------------------------------
# Per-tensor metric block (dense region only)
# ---------------------------------------------------------------------------
def _per_tensor_metrics(ref: torch.Tensor, approx: torch.Tensor) -> Dict[str, Any]:
    """Reconstruction metrics for one tensor (K or V) over the dense region.

    ``ref`` / ``approx`` are ``[B, Hkv, Tbody, D]`` already restricted to the
    dense (non-sink, non-residual) region. All reductions run in fp32.

    Returns a JSON-serializable dict: overall MSE, mean per-token / per-channel
    relative L2, the magnitude/direction sums, and the ``E_M/E_T`` quantile map.
    """
    r = ref.to(torch.float32)
    a = approx.to(torch.float32)

    m = float(common.mse(r, a).item())

    # per-token relative L2: reduce over head_dim (last axis); mean over tokens.
    rl2_token = common.relative_l2(r, a, dim=-1)          # [B,Hkv,Tbody]

    E_M, _, E_T = common.mag_dir_decompose(r, a)          # each [B,Hkv,Tbody]
    em_frac = common.em_fraction_at_quantiles(E_M, E_T, QUANTILES)

    sumEM = float(E_M.sum().item())
    sumET = float(E_T.sum().item())

    # Reconstruction bias: the systematic signed shift a plain MSE hides. The
    # elementwise mean signed error, and -- more telling for KV quant -- the
    # per-token MAGNITUDE bias mean(||approx|| - ||ref||): negative => systematic
    # shrinkage (scale-absorption / clipping under-shoot), tested against
    # TurboQuant unbiasedness and KVarN scale-absorption.
    nr = torch.linalg.vector_norm(r, dim=-1)              # [B,Hkv,Tbody]
    na = torch.linalg.vector_norm(a, dim=-1)
    mean_signed_error = float((a - r).mean().item())
    mean_signed_norm_error = float((na - nr).mean().item())

    return {
        "mse": m,
        "rel_l2_per_token_mean": float(rl2_token.mean().item()),
        "E_M_sum": sumEM,
        "E_T_sum": sumET,
        "mean_signed_error": mean_signed_error,
        "mean_signed_norm_error": mean_signed_norm_error,
        # E_M/E_T fraction at top error quantiles, keyed by percent string.
        "em_fraction_at_quantiles": {f"{q*100:g}%": em_frac[q] for q in QUANTILES},
    }


def _kv_top_quantile_split(
    K: torch.Tensor,
    K_hat: torch.Tensor,
    V: torch.Tensor,
    V_hat: torch.Tensor,
    top_frac: float = 0.05,
) -> Dict[str, float]:
    """Fraction of the worst (top-``top_frac``) per-token errors that lie in K.

    Pools per-token E_T across K and V, ranks descending, and reports what
    fraction of the top-``top_frac`` set are K tokens. SPEC claim: '>98% of
    top-5% errors lie in K'. Also reports the E_M-share within that top-K set
    (errors should be magnitude-dominated).
    """
    EMk, _, ETk = common.mag_dir_decompose(K.to(torch.float32), K_hat.to(torch.float32))
    _, _, ETv = common.mag_dir_decompose(V.to(torch.float32), V_hat.to(torch.float32))

    etk = ETk.reshape(-1)
    etv = ETv.reshape(-1)
    emk = EMk.reshape(-1)
    nK = etk.numel()

    pooled = torch.cat([etk, etv], dim=0)            # K tokens first, then V
    is_K = torch.cat(
        [torch.ones_like(etk, dtype=torch.bool), torch.zeros_like(etv, dtype=torch.bool)]
    )
    n = pooled.numel()
    k = max(1, int(math.ceil(top_frac * n)))
    order = torch.argsort(pooled, descending=True)
    top_idx = order[:k]
    k_in_top = float(is_K[top_idx].to(torch.float32).mean().item())

    # magnitude share among the worst top-5% of K's own tokens
    kk = max(1, int(math.ceil(top_frac * nK)))
    k_order = torch.argsort(etk, descending=True)[:kk]
    em_share_topK = float(
        (emk[k_order].sum() / etk[k_order].sum().clamp_min(1e-30)).item()
    )
    return {
        "top5pct_fraction_in_K": k_in_top,
        "top5pct_K_magnitude_share": em_share_topK,
    }


# ---------------------------------------------------------------------------
# One (method, bits, source-tensor) evaluation
# ---------------------------------------------------------------------------
def _eval_once(
    name: str,
    bits: int,
    extra: Dict[str, Any],
    K: torch.Tensor,
    V: torch.Tensor,
    sink: int,
    residual: int,
) -> Optional[Dict[str, Any]]:
    """Round-trip one method at one bit-width on one (K, V) draw.

    Returns the per-tensor metric block for K and V plus the KV split, or
    ``None`` if the method's group/divisibility constraints make this shape
    infeasible (the caller records the skip reason).
    """
    cfg = dict(extra)
    cfg.setdefault("group_size", 128)
    cfg["k_bits"] = bits
    cfg["v_bits"] = bits
    cfg["sink"] = sink
    cfg["residual"] = residual
    q = build(name, **cfg)

    K_hat, V_hat = q.quantize_dequantize(K, V)

    # Restrict every metric to the dense (non-sink, non-residual) region so the
    # comparison is apples-to-apples across methods (fp16 sink/residual = 0 err).
    T = K.shape[-2]
    lo = max(0, min(sink, T))
    hi = T - max(0, min(residual, T - lo))
    Kd, Khd = K[..., lo:hi, :], K_hat[..., lo:hi, :]
    Vd, Vhd = V[..., lo:hi, :], V_hat[..., lo:hi, :]

    k_metrics = _per_tensor_metrics(Kd, Khd)
    v_metrics = _per_tensor_metrics(Vd, Vhd)
    split = _kv_top_quantile_split(Kd, Khd, Vd, Vhd, top_frac=0.05)

    combined_mse = float(
        common.mse(
            torch.cat([Kd.reshape(-1), Vd.reshape(-1)]),
            torch.cat([Khd.reshape(-1), Vhd.reshape(-1)]),
        ).item()
    )
    return {
        "K": k_metrics,
        "V": v_metrics,
        "combined_mse": combined_mse,
        "kv_split": split,
        "bits_per_element": float(q.bits_per_element(Kd, Vd)),
    }


def _mean_metric_blocks(blocks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Average a list of (identically-structured) metric dicts elementwise.

    Recurses through nested dicts; numeric leaves are averaged, non-numeric
    leaves take the first value. Used to aggregate over seeds.
    """
    if not blocks:
        return {}
    first = blocks[0]
    out: Dict[str, Any] = {}
    for key, val in first.items():
        if isinstance(val, dict):
            out[key] = _mean_metric_blocks([b[key] for b in blocks])
        elif isinstance(val, (int, float)):
            out[key] = float(sum(float(b[key]) for b in blocks) / len(blocks))
        else:
            out[key] = val
    return out


# ---------------------------------------------------------------------------
# Grid over one tensor source (synthetic-averaged or real)
# ---------------------------------------------------------------------------
def _run_grid(
    draws: List[Tuple[torch.Tensor, torch.Tensor]],
    sink: int,
    residual: int,
    rows: Tuple[Tuple[str, str, Dict[str, Any]], ...] = METHOD_ROWS,
) -> Dict[str, Dict[str, Any]]:
    """Build the method x bit-width grid over ``rows``, averaging over ``draws``.

    ``draws`` is a list of (K, V) tensors (one per seed for synthetic, or a
    single real capture). ``rows`` defaults to the full curated ``METHOD_ROWS``;
    callers may pass a subset (e.g. honoring ``--methods``). Returns
    ``{row_label: {bits_str: metric_block}}``; infeasible (method, bits) cells
    carry ``{"skipped": reason}``.
    """
    grid: Dict[str, Dict[str, Any]] = {}
    for name, label, extra in rows:
        grid[label] = {"method": name, "config": dict(extra)}
        for b in BIT_WIDTHS:
            per_seed: List[Dict[str, Any]] = []
            skip_reason: Optional[str] = None
            for (K, V) in draws:
                try:
                    res = _eval_once(name, b, extra, K, V, sink, residual)
                except (ValueError, RuntimeError) as exc:
                    skip_reason = f"{type(exc).__name__}: {exc}"
                    break
                if res is None:
                    skip_reason = "infeasible shape"
                    break
                per_seed.append(res)
            if skip_reason is not None:
                grid[label][f"b{b}"] = {"skipped": skip_reason}
            else:
                grid[label][f"b{b}"] = _mean_metric_blocks(per_seed)
    return grid


# ---------------------------------------------------------------------------
# Data-quality summary
# ---------------------------------------------------------------------------
def _cell_mse(grid: Dict[str, Any], label: str, bits: int) -> Optional[float]:
    cell = grid.get(label, {}).get(f"b{bits}")
    if not isinstance(cell, dict) or "skipped" in cell:
        return None
    return cell.get("combined_mse")


def _summarize(grid: Dict[str, Any]) -> Dict[str, Any]:
    """Method-agnostic data-quality checks over the reconstruction grid.

    These are sanity flags on the measurement itself, NOT a verdict on any
    method: reconstruction MSE must fall monotonically with bit-width, and the
    fp16 / 16-bit round trip must reconstruct to ~0. Per-method comparison is
    assembled by the harness leaderboard from the grid values.
    """
    checks: Dict[str, Any] = {}

    # 1) MSE falls monotonically with bit-width for every (feasible) method.
    mono: Dict[str, bool] = {}
    for label in grid:
        seq = []
        for b in BIT_WIDTHS:
            v = _cell_mse(grid, label, b)
            if v is not None:
                seq.append(v)
        if len(seq) >= 2:
            # non-increasing as bits grow (allow tiny fp noise)
            mono[label] = all(
                seq[i + 1] <= seq[i] + 1e-9 for i in range(len(seq) - 1)
            )
    checks["mse_monotonic_in_bits"] = mono
    checks["mse_monotonic_all"] = bool(mono) and all(mono.values())

    # 2) fp16 reference round-trips to ~0 (sanity), and every method at b=16.
    fp16_mse = _cell_mse(grid, "fp16", 2)  # fp16 ignores bits -> identity
    b16_all_zero = True
    b16_vals: Dict[str, Optional[float]] = {}
    for label in grid:
        v = _cell_mse(grid, label, 16)
        b16_vals[label] = v
        if v is not None and v > 1e-6:
            b16_all_zero = False
    checks["fp16_roundtrip_zero"] = {
        "fp16_mse": fp16_mse,
        "all_methods_b16_zero": b16_all_zero,
        "b16_mse": b16_vals,
    }

    return checks


# ---------------------------------------------------------------------------
# Secondary output-impact analyses (codebook generalization + group sensitivity)
#   Both are metric-layer additions over the SAME Quantizer round trip and the
#   SAME synthetic draws -- no per-method code, no `if method ==` branches. A
#   method that doesn't "do" the thing lands at the trivial value (~0), which is
#   itself honest neutral signal.
# ---------------------------------------------------------------------------
_EXTRA_BITS_DEFAULT = 2
_GROUP_SIZES: Tuple[int, ...] = (32, 64, 128, 256)


def _combined_mse(
    K: torch.Tensor, K_hat: torch.Tensor, V: torch.Tensor, V_hat: torch.Tensor
) -> float:
    """Combined K+V elementwise MSE over the full tensors (fp32)."""
    return float(
        common.mse(
            torch.cat([K.reshape(-1), V.reshape(-1)]),
            torch.cat([K_hat.reshape(-1), V_hat.reshape(-1)]),
        ).item()
    )


def _codebook_generalization_gap(
    rows: Tuple[Tuple[str, str, Dict[str, Any]], ...],
    draws: List[Tuple[torch.Tensor, torch.Tensor]],
    foreign: Tuple[torch.Tensor, torch.Tensor],
    bits: int,
    sink: int,
    residual: int,
) -> Dict[str, Any]:
    """In-sample vs cross-batch reconstruction delta — data-fit-parameter overfit.

    Neutral transfer test (no per-method code). For each test draw ``B`` and one
    independent ``foreign`` draw ``A`` (same generator + shape):

      in_sample = combined MSE of ``quantize_dequantize(B)`` on ``B`` — every
                  data-fit parameter is set on B itself;
      cross     = quantize_dequantize(concat[A, B] along the TOKEN axis), measured
                  on the B half only. Any TENSOR-GLOBAL fit (a shared NUQ codebook,
                  a per-channel scale reduced over tokens) is now estimated on
                  A∪B (half foreign); the per-token / per-group-LOCAL parameters
                  for B's tokens are unchanged because A's length is a multiple of
                  the group, so B's groups stay byte-aligned.

    ``rel_gap = (cross - in_sample) / in_sample`` is the generalization gap: ~0
    for methods whose every parameter is local per group (RTN-token, KIVI, QuaRot,
    KVarN), positive for methods carrying a data-fit codebook OR a token-global
    statistic (KVQuant-NUQ, RTN-channel). Lower = more robust; a ~0 value is
    honest neutral signal, not a penalty. Synthetic-only (uses the shared
    generator's notion of an independent same-distribution draw).
    """
    A_K, A_V = foreign
    T_A = A_K.shape[-2]
    out: Dict[str, Any] = {}
    for name, label, extra in rows:
        per_pair: List[Tuple[float, float]] = []
        skip: Optional[str] = None
        for (B_K, B_V) in draws:
            cfg = dict(extra)
            cfg.setdefault("group_size", 128)
            cfg.update(k_bits=bits, v_bits=bits, sink=sink, residual=residual)
            try:
                B_hat = build(name, **cfg).quantize_dequantize(B_K, B_V)
                in_mse = _combined_mse(B_K, B_hat[0], B_V, B_hat[1])
                K_cat = torch.cat([A_K, B_K], dim=-2)
                V_cat = torch.cat([A_V, B_V], dim=-2)
                K_hc, V_hc = build(name, **cfg).quantize_dequantize(K_cat, V_cat)
                cross_mse = _combined_mse(
                    B_K, K_hc[..., T_A:, :], B_V, V_hc[..., T_A:, :]
                )
            except (ValueError, RuntimeError) as exc:
                skip = f"{type(exc).__name__}: {exc}"
                break
            per_pair.append((in_mse, cross_mse))
        if skip is not None:
            out[label] = {"skipped": skip}
            continue
        if not per_pair:
            continue
        in_mean = sum(p[0] for p in per_pair) / len(per_pair)
        cross_mean = sum(p[1] for p in per_pair) / len(per_pair)
        gap = cross_mean - in_mean
        out[label] = {
            "in_sample_mse": in_mean,
            "cross_batch_mse": cross_mean,
            "gap": gap,
            "rel_gap": gap / max(in_mean, 1e-30),
            "n_pairs": len(per_pair),
        }
    return out


def _group_size_sensitivity(
    rows: Tuple[Tuple[str, str, Dict[str, Any]], ...],
    draws: List[Tuple[torch.Tensor, torch.Tensor]],
    bits: int,
    sink: int,
    residual: int,
    group_sizes: Tuple[int, ...] = _GROUP_SIZES,
) -> Dict[str, Any]:
    """Reconstruction-MSE sensitivity to the quantization group size, per method.

    Generalizes KIVI's group-size ablation to every grouped method (no per-method
    code): re-run the K/V round trip at each feasible group size and report the
    combined-MSE curve plus its coefficient of variation ``cv = std/mean``.
    Methods with no token-axis grouping (fp16, per-tensor / per-token RTN,
    per-channel/per-token KVQuant) are group-invariant -> cv ~ 0; token-grouped
    methods (KIVI/KVarN/...) move with the knob. Lower cv = more robust.

    The curated rows are deduped to one entry per registry method (the swept
    variable IS the group size, so KIVI's g32/g128 rows collapse) and each row's
    own ``group_size`` is dropped from the ctor kwargs before the sweep.
    """
    seen: set = set()
    urows: List[Tuple[str, Dict[str, Any]]] = []
    for name, _label, extra in rows:
        if name in seen:
            continue
        seen.add(name)
        urows.append((name, {k: v for k, v in extra.items() if k != "group_size"}))

    out: Dict[str, Any] = {}
    for name, extra in urows:
        curve: Dict[str, float] = {}
        for g in group_sizes:
            mses: List[float] = []
            feasible = True
            for (K, V) in draws:
                T = K.shape[-2]
                body = T - sink - residual
                if body <= 0 or body % g != 0:
                    feasible = False
                    break
                cfg = dict(extra)
                cfg.update(group_size=g, k_bits=bits, v_bits=bits,
                           sink=sink, residual=residual)
                try:
                    K_hat, V_hat = build(name, **cfg).quantize_dequantize(K, V)
                except (ValueError, RuntimeError):
                    feasible = False
                    break
                mses.append(_combined_mse(K, K_hat, V, V_hat))
            if feasible and mses:
                curve[str(g)] = sum(mses) / len(mses)
        cv: Optional[float] = None
        if len(curve) >= 2:
            vals = list(curve.values())
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / len(vals)
            cv = (var ** 0.5) / mean if mean > 1e-30 else 0.0
        out[name] = {"mse_by_group_size": curve, "cv": cv}
    return out


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def run(args: Any = None, device: Optional[Any] = None) -> Dict[str, Any]:
    """Run Experiment 1 (reconstruction error vs bit-width).

    Args:
        args: namespace / dict / None with optional fields:
            smoke (bool)        tiny shapes + few seeds for a fast self-check.
            real (bool)         also evaluate over real captured K/V.
            n_seeds (int)       synthetic seed count (default 8; smoke -> 2).
            B, Hkv, T, D (int)  synthetic tensor geometry.
            seed (int)          base seed (per-draw seeds derive from it).
            sink, residual (int) three-region fp16 windows (default 0/0).
            real_model (str)    HF model id for capture_real_kv.
            real_seqlen (int)   sequence length for the real capture.
        device: torch device (CUDA if available else CPU when None).

    Returns:
        JSON-serializable dict with ``config``, ``synthetic`` (grid + summary),
        optional ``real`` (grid + summary), and a top-level ``data_quality``
        block of method-agnostic sanity flags distilled from the synthetic grid.
    """
    dev = _resolve_device(device)
    smoke = bool(_get(args, "smoke", False))

    # REGISTRY is the source of method validity. Drift-guard: every curated row's
    # registry name (tuple field 0) must be a real registered method, so a future
    # mis-named row fails loudly. Then honor an OPTIONAL --methods request by
    # selecting the curated rows whose registry name was requested (keeps KIVI's
    # dual g32/g128 rows when 'kivi' is asked); no request -> full METHOD_ROWS.
    validate_methods([r[0] for r in METHOD_ROWS])
    req = _get(args, "methods", None)
    if req:
        validate_methods(list(req))
        rows = tuple(r for r in METHOD_ROWS if r[0] in set(req))
    else:
        rows = METHOD_ROWS

    base_seed = int(_get(args, "seed", 0))
    n_seeds = int(_get(args, "n_seeds", 2 if smoke else 8))
    B = int(_get(args, "B", 1))
    Hkv = int(_get(args, "Hkv", 4 if smoke else data.QWEN3_4B["Hkv"]))
    D = int(_get(args, "D", data.QWEN3_4B["D"]))  # 128 (power of two; Hadamard ok)
    # T must be a multiple of 128 (KVarN/KIVI-G128 token grouping) and of 32
    # (KIVI-G32). 256 (smoke) and 2048 (full) satisfy both, after sink+residual.
    T = int(_get(args, "T", 256 if smoke else 2048))
    sink = int(_get(args, "sink", 0))
    residual = int(_get(args, "residual", 0))
    dtype = torch.float16

    cfg = {
        "smoke": smoke,
        "n_seeds": n_seeds,
        "B": B, "Hkv": Hkv, "T": T, "D": D,
        "sink": sink, "residual": residual,
        "bit_widths": list(BIT_WIDTHS),
        "quantiles": list(QUANTILES),
        "method_rows": [lbl for _, lbl, _ in METHOD_ROWS],
        "device": str(dev),
        "dtype": str(dtype),
        "base_seed": base_seed,
    }

    # -- synthetic draws (>=8 seeds) ---------------------------------------
    _seed_everything(base_seed)
    draws: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for s in range(n_seeds):
        K, V = data.make_synthetic_kv(
            B=B, Hkv=Hkv, T=T, D=D, seed=base_seed + s, device=dev, dtype=dtype
        )
        draws.append((K, V))

    syn_grid = _run_grid(draws, sink, residual, rows)
    syn_summary = _summarize(syn_grid)

    out: Dict[str, Any] = {
        "experiment": "exp1_reconstruction",
        "config": cfg,
        "synthetic": {"grid": syn_grid, "summary": syn_summary},
    }

    # -- secondary output-impact analyses (synthetic; metric-layer, neutral) --
    # Codebook-generalization gap + group-size sensitivity, at one representative
    # bit-width. Both reuse the existing draws; the gap also draws ONE independent
    # foreign batch from the same generator (so it works even at n_seeds=1, e.g.
    # the multi-seed runner). Bounded to <=`extra_metric_max_draws` test draws.
    extra_bits = int(_get(args, "extra_metric_bits", _EXTRA_BITS_DEFAULT))
    extra_max_draws = int(_get(args, "extra_metric_max_draws", 4))
    cfg["extra_metric_bits"] = extra_bits
    cfg["extra_metric_max_draws"] = extra_max_draws
    gap_draws = draws[: max(1, min(extra_max_draws, len(draws)))]
    foreign = data.make_synthetic_kv(
        B=B, Hkv=Hkv, T=T, D=D, seed=base_seed + 9973, device=dev, dtype=dtype
    )
    codebook_gap = _codebook_generalization_gap(
        rows, gap_draws, foreign, extra_bits, sink, residual
    )
    group_sens = _group_size_sensitivity(
        rows, gap_draws, extra_bits, sink, residual, _GROUP_SIZES
    )
    out["generalization"] = {
        "bits": extra_bits,
        "description": "in-sample vs cross-batch (token-axis concat) reconstruction "
                       "delta; ~0 for purely local-per-group methods, positive for "
                       "data-fit codebooks / token-global statistics.",
        "codebook_gap": codebook_gap,
    }
    out["group_sensitivity"] = {
        "bits": extra_bits,
        "group_sizes": list(_GROUP_SIZES),
        "description": "reconstruction-MSE coefficient of variation across group "
                       "sizes; ~0 for group-invariant methods.",
        "by_method": group_sens,
    }

    # -- optional real K/V pass --------------------------------------------
    if bool(_get(args, "real", False)):
        real_model = _get(args, "real_model", "Qwen/Qwen3-4B")
        real_seqlen = int(_get(args, "real_seqlen", T))
        try:
            _seed_everything(base_seed)
            Kr, Vr = data.capture_real_kv(
                model_id=real_model,
                seqlen=real_seqlen,
                device=dev,
                dtype=dtype,
                seed=base_seed,
            )
            # Real capture may yield T not divisible by 128; trim the body to a
            # multiple of G so the grouped K-paths stay feasible (KIVI/KVarN).
            Kr = _trim_body_to_multiple(Kr, sink, residual, multiple=128)
            Vr = _trim_body_to_multiple(Vr, sink, residual, multiple=128)
            real_grid = _run_grid([(Kr, Vr)], sink, residual, rows)
            real_summary = _summarize(real_grid)
            out["real"] = {
                "model": real_model,
                "shape": list(Kr.shape),
                "grid": real_grid,
                "summary": real_summary,
            }
        except Exception as exc:  # pragma: no cover - environment dependent
            out["real"] = {
                "model": real_model,
                "skipped": f"{type(exc).__name__}: {exc}",
            }

    # -- method-agnostic data-quality flags (not a per-method verdict) ------
    fp16_rt = syn_summary.get("fp16_roundtrip_zero", {})
    fp16_mse = fp16_rt.get("fp16_mse")
    # Neutrality sanity for the codebook gap: a purely local-per-group method
    # (rtn_token, per-token scale) CANNOT depend on the foreign batch, so its
    # cross-batch reconstruction must be byte-identical -> rel_gap ~ 0.
    rtn_gap = codebook_gap.get("rtn_token", {})
    local_gap_zero = (
        bool(abs(rtn_gap["rel_gap"]) < 1e-6)
        if isinstance(rtn_gap, dict) and "rel_gap" in rtn_gap
        else None
    )
    out["data_quality"] = {
        "mse_monotonic_all": bool(syn_summary.get("mse_monotonic_all")),
        "fp16_identity_zero": bool(fp16_mse is not None and fp16_mse <= 1e-6),
        "all_methods_b16_zero": bool(fp16_rt.get("all_methods_b16_zero")),
        "local_method_codebook_gap_zero": local_gap_zero,
    }
    return out
