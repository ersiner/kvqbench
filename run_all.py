#!/usr/bin/env python3
"""run_all.py — runnable harness for the kvqbench tensor-level suite.

Drives the four experiment modules in :mod:`kvqbench.experiments`, prints
clean human-readable summary tables (stdlib + torch only), and writes per-
experiment JSON plus a ``summary.json`` carrying per-metric per-method
leaderboard rankings + method-agnostic data-quality flags (and a standalone
``leaderboard.json``).

Design notes
------------
* Stdlib + torch only for the core path. Optional deps (matplotlib via
  ``results/plots.py``; transformers via ``--real``) are lazy-imported and never
  break the core run — a missing optional dep degrades to a recorded note.
* Each experiment exposes ``run(args, device) -> dict`` and reads its config
  from ``args`` (an ``argparse.Namespace``) via attribute access, so a single
  namespace is forwarded to all four.
* Everything is seeded from ``--seed`` (forwarded into each experiment).

Usage
-----
    python run_all.py --smoke
    python run_all.py --experiments 1,2,3,4
    python run_all.py --experiments 1,2,3,4 --real --out results/
    python run_all.py --device cpu --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

# Make the repo root importable when invoked from anywhere.
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# NOTE: ``torch`` and the ``kvqbench.experiments`` runner registry are
# imported LAZILY (inside the functions / code path that actually run
# experiments), so this module stays importable — and ``--help`` /
# ``--report-only`` stay usable — on a machine without torch installed.

# Valid experiment ids (kept torch-free so argparse / report-only never touch
# the experiments package). The id -> runner mapping is built lazily inside
# main()'s experiment-run branch (see _experiment_registry()).
EXPERIMENT_IDS: Tuple[int, ...] = (1, 2, 3, 4)

# Printed in every run/report so readers know exactly what is (and is not) measured.
_SCOPE_BANNER = (
    "Scope: tensor-level KV-cache quantization metrics only (K/V reconstruction, "
    "decode-time error accumulation, outlier structure, memory/throughput). "
    "No end-to-end model accuracy is measured."
)


def _experiment_registry() -> Dict[int, Tuple[str, Callable[..., Dict[str, Any]]]]:
    """Build the id -> (module label, run callable) registry.

    Imported here (not at module top) because ``kvqbench.experiments`` pulls
    in torch transitively; only the experiment-RUN path needs it.
    """
    from kvqbench.experiments import (
        exp1_reconstruction,
        exp2_accumulation,
        exp3_outliers,
        exp4_throughput,
    )

    return {
        1: ("exp1_reconstruction", exp1_reconstruction.run),
        2: ("exp2_accumulation", exp2_accumulation.run),
        3: ("exp3_outliers", exp3_outliers.run),
        4: ("exp4_throughput", exp4_throughput.run),
    }


# ---------------------------------------------------------------------------
# Device / environment helpers
# ---------------------------------------------------------------------------
def resolve_device(spec: str):
    """Resolve ``--device`` ('auto' | 'cuda' | 'cpu' | 'cuda:N')."""
    import torch
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def environment_info(device) -> Dict[str, Any]:
    """Capture a small, JSON-serializable environment fingerprint."""
    import torch
    info: Dict[str, Any] = {
        "pid": os.getpid(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": str(device),
    }
    # Best-effort nvidia-smi probe; CPU / no-nvidia-smi runs must never break.
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            text=True, timeout=10,
        ).strip()
        info["nvidia_smi"] = smi
        # Driver version is the trailing CSV field of the first line; parse it
        # out when the format is as expected, else leave it in nvidia_smi.
        first = smi.splitlines()[0] if smi else ""
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 3:
            info["driver_version"] = parts[-1]
    except Exception as exc:  # pragma: no cover - env dependent
        info["nvidia_smi_error"] = str(exc)
    try:
        cudnn_ver = torch.backends.cudnn.version()
        if cudnn_ver is not None:
            info["cudnn_version"] = cudnn_ver
    except Exception as exc:  # pragma: no cover - env dependent
        info["cudnn_version_error"] = str(exc)
    if torch.cuda.is_available():
        try:
            idx = device.index if device.type == "cuda" and device.index is not None else 0
            info["cuda_version"] = torch.version.cuda
            info["gpu_name"] = torch.cuda.get_device_name(idx)
            props = torch.cuda.get_device_properties(idx)
            info["gpu_total_mem_gb"] = round(props.total_memory / (1024 ** 3), 2)
            info["gpu_capability"] = f"{props.major}.{props.minor}"
        except Exception as exc:  # pragma: no cover - env dependent
            info["gpu_query_error"] = repr(exc)
    return info


# ---------------------------------------------------------------------------
# Pretty-printing helpers (stdlib only)
# ---------------------------------------------------------------------------
def _fmt(v: Any) -> str:
    """Format a scalar cell for a table."""
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "Y" if v else "N"
    if isinstance(v, float):
        if v != v:  # NaN
            return "nan"
        av = abs(v)
        if av != 0 and (av < 1e-3 or av >= 1e5):
            return f"{v:.3e}"
        return f"{v:.4g}"
    if isinstance(v, (int,)):
        return str(v)
    s = str(v)
    return s if len(s) <= 40 else s[:37] + "..."


def _print_table(title: str, headers: List[str], rows: List[List[Any]]) -> None:
    """Print a simple fixed-width table."""
    print()
    print(title)
    if not rows:
        print("  (no rows)")
        return
    cells = [[_fmt(h) for h in headers]] + [[_fmt(c) for c in r] for r in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    sep = "  ".join("-" * w for w in widths)
    head = "  ".join(cells[0][i].ljust(widths[i]) for i in range(len(headers)))
    print("  " + head)
    print("  " + sep)
    for r in cells[1:]:
        print("  " + "  ".join(r[i].ljust(widths[i]) for i in range(len(headers))))


def _safe(d: Any, *path: Any, default: Any = None) -> Any:
    """Nested ``dict.get`` that never raises (missing key/type -> default)."""
    cur = d
    for p in path:
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            return default
    return cur


# ---------------------------------------------------------------------------
# Per-experiment summary printers (best-effort; never raise)
# ---------------------------------------------------------------------------
def _print_data_quality(dq: Any) -> None:
    """Print an experiment's data_quality flags (a labeled dict of sanity bools)."""
    if not isinstance(dq, dict) or not dq:
        return
    print("  data_quality:")
    for k, v in dq.items():
        print(f"    {k}: {_fmt(v)}")


def _summary_exp1(res: Dict[str, Any]) -> None:
    grid = _safe(res, "synthetic", "grid", default={})
    bits = _safe(res, "config", "bit_widths", default=[2, 3, 4, 8, 16])
    headers = ["method"] + [f"b{b}_Kmse" for b in bits]
    rows: List[List[Any]] = []
    for label, cells in grid.items():
        if not isinstance(cells, dict):
            continue
        row: List[Any] = [label]
        for b in bits:
            cell = cells.get(f"b{b}")
            if isinstance(cell, dict) and "skipped" not in cell:
                row.append(_safe(cell, "K", "mse"))
            else:
                row.append("skip" if isinstance(cell, dict) else None)
        rows.append(row)
    _print_table("Exp1 — K reconstruction MSE (synthetic, dense region)", headers, rows)
    print()
    _print_data_quality(res.get("data_quality"))
    if "real" in res:
        if "skipped" in res["real"]:
            print("  real KV: skipped (" + str(res["real"]["skipped"]) + ")")
        else:
            print("  real KV: " + str(_safe(res, "real", "model")) +
                  " shape=" + str(_safe(res, "real", "shape")))


def _summary_exp2(res: Dict[str, Any]) -> None:
    curves = res.get("curves", {})
    steps = res.get("eval_steps", [])
    last = steps[-1] if steps else "?"
    headers = ["bits", "method", "acc_MAE@last", "static_MAE@last", "gap_to_fp16@last"]
    rows: List[List[Any]] = []
    gaps = res.get("gap_to_fp16", {})
    for bkey, methods in curves.items():
        for m, regimes in methods.items():
            acc = _safe(regimes, "accumulated", "mae", default=[])
            stat = _safe(regimes, "static", "mae", default=[])
            gap = _safe(gaps, bkey, m, "mae", "gap_last")
            rows.append([
                bkey, m,
                acc[-1] if acc else None,
                stat[-1] if stat else None,
                gap,
            ])
    _print_table(f"Exp2 — attention-output error accumulation (@ context t={last})",
                 headers, rows)
    print()
    _print_data_quality(res.get("data_quality"))


def _summary_exp3(res: Dict[str, Any]) -> None:
    stats = res.get("stats", {})
    headers = ["variant", "K_magdiff_iqr", "K_offdiag_mass", "K_EM/ET@top5%",
               "top5%_in_K"]
    rows: List[List[Any]] = []
    for vname, blk in stats.items():
        diag = blk.get("diagnostics", {}) if isinstance(blk, dict) else {}
        rows.append([
            vname,
            diag.get("K_magnitude_diff_iqr"),
            diag.get("K_joint_offdiag_mass"),
            diag.get("K_em_fraction_top5pct"),
            diag.get("top5pct_count_fraction_in_K"),
        ])
    _print_table("Exp3 — token-scale outlier analysis (per variant)", headers, rows)
    inc = res.get("incoherence_reduction_factors_K", {})
    if inc:
        print()
        print("  Hadamard incoherence reduction (K), >1 == improved:")
        for k, v in inc.items():
            print(f"    {k}: {_fmt(v)}")


def _summary_exp4(res: Dict[str, Any]) -> None:
    mem = res.get("memory", {})
    headers = ["method", "nominal_bpe", "eff_bpe", "compress_vs_fp16", "state_bytes"]
    rows: List[List[Any]] = []
    # memory is keyed by method name; the row dict carries no 'method' field, so
    # the dict key IS the method label.
    mem_items = list(mem.items()) if isinstance(mem, dict) else []
    for label, blk in mem_items:
        if not isinstance(blk, dict):
            continue
        rows.append([
            blk.get("method", label),
            blk.get("method_bits_per_element", blk.get("paper_bits_per_element")),
            blk.get("effective_bits_per_element"),
            blk.get("compression_vs_fp16", blk.get("compression_vs_fp16_paper")),
            blk.get("state_bytes_total"),
        ])
    _print_table("Exp4 — memory / bits-per-element", headers, rows)

    # KVarN-vs-KIVI dequant overhead gap: deep-dive only (absent in the neutral
    # default), so print it only when exp4 actually emitted it.
    deq = res.get("dequant_latency", {})
    gap = _safe(deq, "max_gap_pct_fused")
    if not isinstance(gap, (int, float)):
        gap = _safe(deq, "max_gap_pct")  # back-compat fallback
    gap_full = _safe(deq, "max_gap_pct_full")
    if isinstance(gap, (int, float)) or isinstance(gap_full, (int, float)):
        print()
        print("  [deep-dive] dequant KVarN-vs-KIVI max gap (fused, Fig.11): " +
              _fmt(gap) + ("%" if isinstance(gap, (int, float)) else ""))
        print("  [deep-dive] dequant KVarN-vs-KIVI max gap (full, incl. inverse Hadamard): " +
              _fmt(gap_full) + ("%" if isinstance(gap_full, (int, float)) else ""))
    print("  timing backend: " + str(_safe(res, "config", "timing_backend")))
    _print_data_quality(res.get("data_quality"))


_SUMMARY_PRINTERS: Dict[int, Callable[[Dict[str, Any]], None]] = {
    1: _summary_exp1,
    2: _summary_exp2,
    3: _summary_exp3,
    4: _summary_exp4,
}


# ---------------------------------------------------------------------------
# Leaderboard rankings + data-quality rollup
# ---------------------------------------------------------------------------
def _rank(method_values: Dict[str, float], higher_is_better: bool) -> List[Dict[str, Any]]:
    """Sort ``{method: value}`` best-first into ``[{method, value, rank}]``.

    Ties share a rank (competition ranking: 1, 2, 2, 4). Non-finite / non-numeric
    values (and bools) are dropped.
    """
    items = [
        (m, float(v)) for m, v in method_values.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v
    ]
    items.sort(key=lambda kv: kv[1], reverse=higher_is_better)
    out: List[Dict[str, Any]] = []
    last_val: Optional[float] = None
    rank = 0
    for i, (m, v) in enumerate(items):
        if last_val is None or v != last_val:
            rank = i + 1
            last_val = v
        out.append({"method": m, "value": v, "rank": rank})
    return out


def _metric(method_values: Dict[str, float], higher_is_better: bool) -> Dict[str, Any]:
    """Wrap a ranked metric with its better-direction (for transparent rendering)."""
    return {
        "direction": "higher" if higher_is_better else "lower",
        "ranking": _rank(method_values, higher_is_better),
    }


def extract_metric_values(
    results: Dict[str, Dict[str, Any]], source: str = "synthetic"
) -> Dict[str, Any]:
    """Per-metric per-method raw VALUES (pre-ranking) across experiments.

    Returns ``{exp: {metric: {"higher_is_better": bool, "values": {method: val}}}}``.
    Shared by the single-run leaderboard and the multi-seed aggregator so both see
    exactly the same metric definitions.

    ``source`` selects which exp1 reconstruction grid to rank: ``"synthetic"``
    (default) or ``"real"`` -- exp1 always produces BOTH (a synthetic grid plus,
    on a ``--real`` run, a real grid), so a real leaderboard must read the real
    grid rather than the always-present synthetic one. exp2/exp4 reflect whatever
    data their run used, so they are read as-is. The codebook-generalization gap
    and group-size sweep are synthetic-only by construction (the transfer test's
    foreign batch is a synthetic draw), so they are emitted only for
    ``source == "synthetic"``.
    """
    out: Dict[str, Any] = {}

    # exp1 -- reconstruction MSE per bit-width (lower is better). 16-bit is the
    # lossless reference (trivially ~0) and is omitted. Plus the new output-impact
    # additions: |magnitude reconstruction bias| (unbiasedness), the
    # codebook-generalization gap, and the group-size sensitivity (all lower-better).
    r1 = results.get("exp1")
    if isinstance(r1, dict) and not r1.get("error"):
        grid = _safe(r1, source, "grid", default={})
        bits = _safe(r1, "config", "bit_widths", default=[2, 3, 4, 8, 16])
        exp1: Dict[str, Any] = {}
        for b in bits:
            if not isinstance(b, int) or b >= 16:
                continue
            cmse: Dict[str, float] = {}
            kbias: Dict[str, float] = {}
            for label, cells in (grid.items() if isinstance(grid, dict) else []):
                if not isinstance(cells, dict):
                    continue
                cell = cells.get(f"b{b}")
                if not isinstance(cell, dict) or "skipped" in cell:
                    continue
                cm = cell.get("combined_mse")
                if isinstance(cm, (int, float)):
                    cmse[label] = cm
                nb = _safe(cell, "K", "mean_signed_norm_error")
                if isinstance(nb, (int, float)) and not isinstance(nb, bool):
                    kbias[label] = abs(nb)
            if cmse:
                exp1[f"combined_mse@b{b}"] = {"higher_is_better": False, "values": cmse}
            if kbias:
                exp1[f"abs_norm_bias_K@b{b}"] = {"higher_is_better": False, "values": kbias}
        # Codebook-generalization gap + group-size sweep are synthetic-only (the
        # transfer test's foreign batch is a synthetic draw), so they join the
        # leaderboard only for the synthetic source.
        if source == "synthetic":
            gblk = _safe(r1, "generalization", "codebook_gap", default={})
            if isinstance(gblk, dict):
                gbits = _safe(r1, "generalization", "bits", default=2)
                vals = {lbl: c["rel_gap"] for lbl, c in gblk.items()
                        if isinstance(c, dict) and isinstance(c.get("rel_gap"), (int, float))}
                if vals:
                    exp1[f"codebook_generalization_gap@b{gbits}"] = {
                        "higher_is_better": False, "values": vals}
            sblk = _safe(r1, "group_sensitivity", "by_method", default={})
            if isinstance(sblk, dict):
                sbits = _safe(r1, "group_sensitivity", "bits", default=2)
                vals = {nm: c["cv"] for nm, c in sblk.items()
                        if isinstance(c, dict) and isinstance(c.get("cv"), (int, float))}
                if vals:
                    exp1[f"group_size_sensitivity@b{sbits}"] = {
                        "higher_is_better": False, "values": vals}
        if exp1:
            out["exp1"] = exp1

    # exp2 -- accumulated attention drift @ last step per bit-width (lower better):
    # the original MAE plus the output-impact additions (attention-distribution KL,
    # |inner-product bias|, bias fraction, attention-weighted recon focus ratio),
    # and the accumulation SLOPES d(error)/d(context) from the signed gap vs fp16.
    r2 = results.get("exp2")
    if isinstance(r2, dict) and not r2.get("error"):
        curves = r2.get("curves", {})
        gaps = r2.get("gap_to_fp16", {})
        exp2: Dict[str, Any] = {}

        def _last(seq: Any) -> Any:
            return seq[-1] if isinstance(seq, list) and seq else None

        def _isnum(v: Any) -> bool:
            return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v

        # (accumulated-curve key, leaderboard prefix, optional value transform).
        # Every output-impact metric _drift_at computes is surfaced: both KL
        # directions, the full bias+variance split (|bias|, variance, bias share),
        # and the attention-weighted recon error (absolute AND focus ratio).
        acc_specs = (
            ("mae", "accumulated_mae_last", None),
            ("attn_kl", "attn_kl_last", None),
            ("attn_kl_rev", "attn_kl_rev_last", None),
            ("logit_bias", "abs_logit_bias_last", abs),
            ("logit_var", "logit_var_last", None),
            ("logit_bias_frac", "logit_bias_frac_last", None),
            ("attn_wht_recon_k", "attn_wht_recon_k_last", None),
            ("attn_wht_recon_ratio", "attn_wht_recon_ratio_last", None),
        )
        if isinstance(curves, dict):
            for bkey, methods in curves.items():
                if not isinstance(methods, dict):
                    continue
                for ckey, prefix, fn in acc_specs:
                    vals = {}
                    for m, regimes in methods.items():
                        v = _last(_safe(regimes, "accumulated", ckey, default=[]))
                        if _isnum(v):
                            vals[m] = fn(v) if fn else v
                    if vals:
                        exp2[f"{prefix}@b{bkey}"] = {"higher_is_better": False, "values": vals}
        # accumulation slope (added error per token of context) from gap vs fp16.
        if isinstance(gaps, dict):
            for bkey, methods in gaps.items():
                if not isinstance(methods, dict):
                    continue
                for gkey, prefix in (("logit_mse", "logit_mse_slope"),
                                     ("attn_kl", "attn_kl_slope"),
                                     ("attn_kl_rev", "attn_kl_rev_slope")):
                    vals = {}
                    for m, per_metric in methods.items():
                        sl = _safe(per_metric, gkey, "slope")
                        if _isnum(sl):
                            vals[m] = sl
                    if vals:
                        exp2[f"{prefix}@b{bkey}"] = {"higher_is_better": False, "values": vals}
        if exp2:
            out["exp2"] = exp2

    # exp4 -- efficiency: effective bits/elem + compression + stored bytes.
    r4 = results.get("exp4")
    if isinstance(r4, dict) and not r4.get("error"):
        mem = r4.get("memory", {})
        eff: Dict[str, float] = {}
        comp: Dict[str, float] = {}
        sbytes: Dict[str, float] = {}
        if isinstance(mem, dict):
            for m, blk in mem.items():
                if not isinstance(blk, dict):
                    continue
                e = blk.get("effective_bits_per_element")
                if isinstance(e, (int, float)):
                    eff[m] = e
                c = blk.get("compression_vs_fp16", blk.get("compression_vs_fp16_paper"))
                if isinstance(c, (int, float)):
                    comp[m] = c
                s = blk.get("state_bytes_total")
                if isinstance(s, (int, float)):
                    sbytes[m] = s
        exp4: Dict[str, Any] = {}
        if eff:
            exp4["effective_bits_per_element"] = {"higher_is_better": False, "values": eff}
        if comp:
            exp4["compression_vs_fp16"] = {"higher_is_better": True, "values": comp}
        if sbytes:
            exp4["state_bytes_total"] = {"higher_is_better": False, "values": sbytes}
        if exp4:
            out["exp4"] = exp4

    return out


def build_leaderboard_rankings(
    results: Dict[str, Dict[str, Any]], source: str = "synthetic"
) -> Dict[str, Any]:
    """Per-metric per-method rankings across experiments (method-agnostic).

    Each experiment contributes the metrics it measures per method; every metric
    ranks ALL methods that ran, with an explicit better-direction. No method is
    privileged and no paper threshold is applied -- the raw measurements decide
    the order. (exp3 is diagnostic-only and joins once it sweeps all methods.)
    ``source`` (``"synthetic"`` | ``"real"``) selects the exp1 reconstruction grid.
    """
    return {
        exp: {
            metric: _metric(spec["values"], spec["higher_is_better"])
            for metric, spec in metrics.items()
        }
        for exp, metrics in extract_metric_values(results, source=source).items()
    }


def collect_data_quality(results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Gather each experiment's method-agnostic data_quality flags + an overall."""
    per_exp: Dict[str, Any] = {}
    flags: List[bool] = []
    for key, res in results.items():
        if not isinstance(res, dict):
            continue
        dq = res.get("data_quality")
        if dq is None:
            continue
        per_exp[key] = dq
        if isinstance(dq, dict):
            flags.extend(v for v in dq.values() if isinstance(v, bool))
    return {
        "per_experiment": per_exp,
        "all_passed": bool(flags) and all(flags),
        "n_flags": len(flags),
        "n_passed": sum(1 for v in flags if v),
    }


# Default bits/element budgets the matched-budget selector reports at.
_PARETO_BUDGETS = (2.0, 2.25, 2.5, 3.0, 4.0, 8.0)


def build_pareto(results: Dict[str, Dict[str, Any]],
                 budgets=_PARETO_BUDGETS, source: str = "synthetic") -> Dict[str, Any]:
    """Quality-vs-bits Pareto frontier + matched-budget selector, from exp1.

    exp1's grid cells carry both ``bits_per_element`` (each method's own budget at
    that config) and ``combined_mse`` (quality), so each (method, bit-width) is a
    point in (bits/elem, MSE) space -- a fair, budget-aware comparison that does
    not privilege any nominal bit-width. ``source`` (``"synthetic"`` | ``"real"``)
    selects which exp1 grid the points come from. Returns:
      points         -- every {method, bits, bits_per_element, mse} (16-bit excluded);
      frontier       -- non-dominated points (no other has both lower bits/elem AND
                        lower MSE), sorted by bits/elem;
      matched_budget -- per target budget, the lowest-MSE point with bits/elem <=
                        target (the method to pick at that budget).
    """
    r1 = results.get("exp1")
    if not isinstance(r1, dict) or r1.get("error"):
        return {}
    grid = _safe(r1, source, "grid", default={})
    bit_widths = _safe(r1, "config", "bit_widths", default=[2, 3, 4, 8, 16])
    points: List[Dict[str, Any]] = []
    for label, cells in (grid.items() if isinstance(grid, dict) else []):
        if not isinstance(cells, dict):
            continue
        for b in bit_widths:
            if not isinstance(b, int) or b >= 16:
                continue
            cell = cells.get(f"b{b}")
            if not isinstance(cell, dict) or "skipped" in cell:
                continue
            bpe = cell.get("bits_per_element")
            mse = cell.get("combined_mse")
            if isinstance(bpe, (int, float)) and isinstance(mse, (int, float)):
                points.append({"method": label, "bits": b,
                               "bits_per_element": float(bpe), "mse": float(mse)})
    if not points:
        return {}

    def _dominated(p: Dict[str, Any]) -> bool:
        for q in points:
            if q is p:
                continue
            if (q["bits_per_element"] <= p["bits_per_element"] and q["mse"] <= p["mse"]
                    and (q["bits_per_element"] < p["bits_per_element"] or q["mse"] < p["mse"])):
                return True
        return False

    frontier = sorted((p for p in points if not _dominated(p)),
                      key=lambda p: (p["bits_per_element"], p["mse"]))

    matched: Dict[str, Any] = {}
    for tgt in budgets:
        cands = [p for p in points if p["bits_per_element"] <= tgt + 1e-9]
        matched[f"{tgt:g}"] = (
            min(cands, key=lambda p: p["mse"]) if cands else None
        )
    return {"points": points, "frontier": frontier, "matched_budget": matched}


def _print_pareto(pareto: Dict[str, Any]) -> None:
    """Render the matched-budget table + Pareto frontier (quality vs bits/elem)."""
    if not isinstance(pareto, dict) or not pareto:
        return
    matched = pareto.get("matched_budget", {})
    if isinstance(matched, dict) and matched:
        headers = ["budget bits/elem", "best method", "bits", "actual bpe", "MSE"]
        rows = []
        for tgt, sel in matched.items():
            if isinstance(sel, dict):
                rows.append([tgt, sel.get("method"), sel.get("bits"),
                             sel.get("bits_per_element"), sel.get("mse")])
            else:
                rows.append([tgt, "-", "-", "-", "-"])
        _print_table("Matched-budget selector (lowest reconstruction MSE at <= budget)",
                     headers, rows)
    frontier = pareto.get("frontier", [])
    if isinstance(frontier, list) and frontier:
        headers = ["method", "bits", "bits/elem", "MSE"]
        rows = [[p.get("method"), p.get("bits"), p.get("bits_per_element"), p.get("mse")]
                for p in frontier]
        _print_table("Quality-vs-bits Pareto frontier (non-dominated)", headers, rows)


def _fidelity_table() -> Dict[str, Any]:
    """Per-method implementation fidelity from the registry (imports torch).

    Surfaces the P1 metadata (faithful / approximate + deltas) into the summary
    so every result is read alongside how faithfully each method is implemented.
    """
    from kvqbench.methods import REGISTRY, method_fidelity, method_deltas
    return {
        name: {"fidelity": method_fidelity(name), "deltas": method_deltas(name)}
        for name in sorted(REGISTRY)
    }


def _print_fidelity_table(fidelity: Dict[str, Any]) -> None:
    """Render per-method fidelity (faithful/approximate + short delta keys)."""
    if not isinstance(fidelity, dict) or not fidelity:
        return
    headers = ["method", "fidelity", "deltas"]
    rows = []
    for name, meta in fidelity.items():
        if not isinstance(meta, dict):
            continue
        deltas = meta.get("deltas") or {}
        note = "; ".join(deltas.keys()) if isinstance(deltas, dict) and deltas else "-"
        rows.append([name, meta.get("fidelity"), note])
    _print_table("Method fidelity (implementation vs published method)", headers, rows)


# ---------------------------------------------------------------------------
# JSON serialization (tolerate stray tensors / non-serializable leaves)
# ---------------------------------------------------------------------------
def _json_default(o: Any) -> Any:
    import torch
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, (torch.device, torch.dtype)):
        return str(o)
    if hasattr(o, "tolist"):
        try:
            return o.tolist()
        except Exception:
            pass
    return str(o)


def write_json(path: str, obj: Any) -> None:
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=_json_default, sort_keys=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="run_all.py",
        description="Run the kvqbench tensor-level KV-quantization suite.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--experiments", default="1,2,3,4",
        help="Comma-separated experiment ids to run (subset of 1,2,3,4).",
    )
    p.add_argument(
        "--smoke", action="store_true",
        help="Tiny shapes / few iters for a fast (seconds) self-check.",
    )
    p.add_argument(
        "--real", action="store_true",
        help="Also attempt real-KV capture (needs transformers + a model); "
             "degrades gracefully to synthetic with a recorded note.",
    )
    p.add_argument(
        "--device", default="auto",
        help="auto | cpu | cuda | cuda:N",
    )
    p.add_argument(
        "--out", default="results/",
        help="Output directory for per-experiment + summary JSON.",
    )
    p.add_argument(
        "--seed", type=int, default=0,
        help="Master seed forwarded to every experiment.",
    )
    p.add_argument(
        "--no-tables", action="store_true",
        help="Suppress the human-readable summary tables (JSON still written).",
    )
    p.add_argument(
        "--report-only", type=str, default=None, dest="report_only",
        help="Re-render summary tables + leaderboard rankings from already-saved "
             "JSON in this results directory, WITHOUT re-running (no torch needed).",
    )
    p.add_argument(
        "--plots", action="store_true",
        help="After running, render figures via results/plots.py if matplotlib "
             "is available (never blocks).",
    )
    p.add_argument(
        "--real-seqlen", type=int, default=8192, dest="real_seqlen",
        help="Sequence length for real-KV capture (caps GPU memory; synthetic "
             "sweeps are unaffected).",
    )
    p.add_argument(
        "--real-model", default="Qwen/Qwen3-4B", dest="real_model",
        help="HF model id for real-KV capture (must be ungated, e.g. Qwen3/Qwen2.5).",
    )
    p.add_argument(
        "--methods", type=str, default=None,
        help="Comma-separated registry method names to run (applies to "
             "exp1/exp2/exp3/exp4). Omit to use each experiment's curated default "
             "(all registry methods for exp3).",
    )
    p.add_argument(
        "--kvarn-deepdive", action="store_true", dest="kvarn_deepdive",
        help="Opt-in KVarN-specific deep dive: runs the Hadamard/VarN component "
             "ablation module and enables exp4's KVarN-vs-KIVI fused-dequant gap + "
             "Sinkhorn-convergence sub-protocols (off by default; not part of the "
             "neutral leaderboard).",
    )
    return p.parse_args(argv)


def _parse_experiment_ids(spec: str) -> List[int]:
    ids: List[int] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        n = int(tok)
        if n not in EXPERIMENT_IDS:
            raise SystemExit(f"Unknown experiment id {n!r}; valid: {sorted(EXPERIMENT_IDS)}")
        if n not in ids:
            ids.append(n)
    if not ids:
        raise SystemExit("No experiments selected.")
    return ids


def _print_rankings_summary(
    leaderboard: Dict[str, Any], data_quality: Dict[str, Any], exp_ids: List[int]
) -> None:
    """Render per-metric leaderboard rankings + data-quality flags (run/report)."""
    print()
    print("=" * 72)
    print("LEADERBOARD — per-metric rankings (all methods; no method privileged)")
    print("=" * 72)
    lb = leaderboard if isinstance(leaderboard, dict) else {}
    any_metric = False
    for key in (f"exp{n}" for n in exp_ids):
        metrics = lb.get(key)
        if not isinstance(metrics, dict):
            continue
        for metric, blk in metrics.items():
            if not isinstance(blk, dict):
                continue
            direction = blk.get("direction", "lower")
            ranking = blk.get("ranking", [])
            headers = ["rank", "method", "value"]
            rows = [[e.get("rank"), e.get("method"), e.get("value")] for e in ranking]
            _print_table(f"[{key}] {metric}  ({direction} is better)", headers, rows)
            any_metric = True
    if not any_metric:
        print("  (no rankings available)")

    # data-quality flags (method-agnostic sanity, NOT a per-method verdict)
    dq = data_quality if isinstance(data_quality, dict) else {}
    per_exp = dq.get("per_experiment", {})
    if isinstance(per_exp, dict) and per_exp:
        print()
        print("  data-quality flags:")
        for key, flags in per_exp.items():
            if isinstance(flags, dict):
                for k, v in flags.items():
                    print(f"    {key}.{k}: {_fmt(v)}")
        print(f"  data_quality all_passed : {dq.get('all_passed')}  "
              f"({dq.get('n_passed')}/{dq.get('n_flags')} flags)")


def report_only(out_dir: str) -> int:
    """Re-render saved experiment tables + leaderboard from JSON, no torch / no run.

    Reuses the existing ``_SUMMARY_PRINTERS`` and rankings renderer; loads are
    individually guarded so a missing/partial file is skipped, never fatal.
    """
    out_dir = os.path.abspath(out_dir)
    print("=" * 72)
    print("kvqbench — REPORT-ONLY (re-render from saved JSON, no run)")
    print("=" * 72)
    print("  " + _SCOPE_BANNER)
    print(f"  results dir : {out_dir}")

    if not os.path.isdir(out_dir):
        print(f"  (results directory not found: {out_dir})")
        return 1

    # ----- per-experiment summary tables ---------------------------------
    for n in EXPERIMENT_IDS:
        for suffix in ("synthetic", "real"):
            path = os.path.join(out_dir, f"exp{n}_{suffix}.json")
            if not os.path.exists(path):
                continue
            print()
            print("-" * 72)
            print(f"[exp{n} {suffix}] {os.path.basename(path)}")
            print("-" * 72)
            try:
                with open(path) as fh:
                    res = json.load(fh)
                if isinstance(res, dict) and res.get("error"):
                    print(f"  (recorded error: {res.get('error')})")
                    continue
                _SUMMARY_PRINTERS[n](res)
            except Exception as exc:
                print(f"  (skipped: {type(exc).__name__}: {exc})")

    # ----- leaderboard rankings + data-quality ---------------------------
    # Prefer summary.json; fall back to suffix-specific summaries if present.
    rendered = False
    for fname in ("summary.json", "summary_synthetic.json", "summary_real.json"):
        path = os.path.join(out_dir, fname)
        if not os.path.exists(path):
            continue
        try:
            with open(path) as fh:
                summary = json.load(fh)
            sd = summary if isinstance(summary, dict) else {}
            leaderboard = sd.get("rankings", {})
            data_quality = sd.get("data_quality", {})
            exp_ids = sd.get("experiments_run") or list(EXPERIMENT_IDS)
            print()
            print(f"=== leaderboard from {fname} ===")
            _print_rankings_summary(leaderboard, data_quality, exp_ids)
            _print_pareto(sd.get("pareto", {}))
            _print_fidelity_table(sd.get("method_fidelity", {}))
            rendered = True
        except Exception as exc:
            print(f"  (leaderboard {fname} skipped: {type(exc).__name__}: {exc})")
    if not rendered:
        print()
        print("  (no summary*.json found to render a leaderboard)")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    # Report-only: re-render saved JSON without torch / experiments / device.
    if args.report_only is not None:
        return report_only(args.report_only)
    # Parse --methods into a list on the namespace (forwarded to every
    # experiment). With no --methods, REMOVE the attribute so each experiment's
    # ``_get(args, 'methods', <curated default>)`` falls through to its default
    # and behaves EXACTLY as before (the experiments read the attribute via
    # getattr, whose default only fires when the attribute is absent).
    if isinstance(args.methods, str) and args.methods.strip():
        args.methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    else:
        delattr(args, "methods")
    exp_ids = _parse_experiment_ids(args.experiments)
    device = resolve_device(args.device)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    env = environment_info(device)
    suffix = "real" if args.real else "synthetic"

    print("=" * 72)
    print("kvqbench — tensor-level KV-cache quantization suite")
    print("=" * 72)
    print("  " + _SCOPE_BANNER)
    print(f"  experiments : {exp_ids}")
    print(f"  device      : {device}  (cuda_available={env['cuda_available']})")
    if env.get("gpu_name"):
        print(f"  gpu         : {env['gpu_name']} "
              f"({env.get('gpu_total_mem_gb','?')} GB, cc {env.get('gpu_capability','?')})")
    print(f"  torch       : {env['torch']}  cuda={env.get('cuda_version')}")
    print(f"  mode        : {'SMOKE' if args.smoke else 'FULL'}"
          f"{'  +REAL' if args.real else ''}")
    print(f"  seed        : {args.seed}")
    print(f"  out         : {out_dir}")

    results: Dict[str, Dict[str, Any]] = {}
    timings: Dict[str, float] = {}

    # Build the runner registry here (imports torch via kvqbench.experiments).
    experiments = _experiment_registry()

    for n in exp_ids:
        modname, runner = experiments[n]
        print()
        print("-" * 72)
        print(f"[exp{n}] {modname} — running ...")
        print("-" * 72)
        t0 = time.perf_counter()
        try:
            res = runner(args, device)
        except Exception as exc:  # keep going; record the failure
            import traceback
            tb = traceback.format_exc()
            print(f"[exp{n}] ERROR: {type(exc).__name__}: {exc}")
            res = {"experiment": modname, "error": f"{type(exc).__name__}: {exc}",
                   "traceback": tb}
        dt = time.perf_counter() - t0
        timings[f"exp{n}"] = dt
        results[f"exp{n}"] = res

        # per-experiment JSON
        out_path = os.path.join(out_dir, f"exp{n}_{suffix}.json")
        write_json(out_path, res)
        print(f"[exp{n}] done in {dt:.2f}s -> {out_path}")

        if not args.no_tables and not res.get("error"):
            try:
                _SUMMARY_PRINTERS[n](res)
            except Exception as exc:  # printing must never break the run
                print(f"[exp{n}] (summary print skipped: {type(exc).__name__}: {exc})")

    # ----- leaderboard rankings + data-quality ---------------------------
    # The exp1 reconstruction grid is read from ``suffix`` (real vs synthetic) so
    # a --real run produces a genuinely REAL leaderboard (exp1 always emits a
    # synthetic grid too, hence the explicit source). exp2/exp4 reflect their run.
    rankings = build_leaderboard_rankings(results, source=suffix)
    data_quality = collect_data_quality(results)
    pareto = build_pareto(results, source=suffix)
    fidelity = _fidelity_table()
    summary = {
        "suite": "kvqbench",
        "mode": "smoke" if args.smoke else "full",
        "real": bool(args.real),
        "source": suffix,
        "seed": args.seed,
        "scope": _SCOPE_BANNER,
        "experiments_run": exp_ids,
        "environment": env,
        "timings_sec": timings,
        "method_fidelity": fidelity,
        "rankings": rankings,
        "pareto": pareto,
        "data_quality": data_quality,
    }
    # A --real run writes SUFFIXED files (summary_real.json / leaderboard_real.json)
    # so it never clobbers the clean synthetic summary.json / leaderboard.json (the
    # canonical names the README + report_only reference). report_only already
    # looks for summary{,_synthetic,_real}.json.
    summary_path = os.path.join(
        out_dir, "summary_real.json" if args.real else "summary.json")
    write_json(summary_path, summary)
    # Standalone leaderboard deliverable (rankings + pareto + data-quality).
    leaderboard_path = os.path.join(
        out_dir, "leaderboard_real.json" if args.real else "leaderboard.json")
    write_json(leaderboard_path,
               {"rankings": rankings, "pareto": pareto, "data_quality": data_quality})

    _print_rankings_summary(rankings, data_quality, exp_ids)
    _print_pareto(pareto)
    _print_fidelity_table(fidelity)
    print(f"  summary written       : {summary_path}")
    print(f"  leaderboard written   : {leaderboard_path}")

    # ----- optional KVarN deep-dive (opt-in; NOT part of the neutral leaderboard) -
    if getattr(args, "kvarn_deepdive", False):
        print()
        print("-" * 72)
        print("[kvarn-deepdive] KVarN component ablation — running ...")
        print("-" * 72)
        try:
            from kvqbench.experiments import kvarn_deepdive
            dd = kvarn_deepdive.run(args, device)
        except Exception as exc:
            import traceback
            print(f"[kvarn-deepdive] ERROR: {type(exc).__name__}: {exc}")
            dd = {"experiment": "kvarn_deepdive",
                  "error": f"{type(exc).__name__}: {exc}",
                  "traceback": traceback.format_exc()}
        dd_path = os.path.join(out_dir, f"kvarn_deepdive_{suffix}.json")
        write_json(dd_path, dd)
        if not args.no_tables and not dd.get("error"):
            try:
                _summary_exp3(dd)  # deep-dive mirrors exp3's stats structure
            except Exception as exc:
                print(f"[kvarn-deepdive] (summary print skipped: {type(exc).__name__}: {exc})")
        print(f"[kvarn-deepdive] done -> {dd_path}")

    # ----- optional plots -------------------------------------------------
    if args.plots:
        _maybe_plot(out_dir)

    # exit non-zero only on a hard crash. Method rankings are a scientific
    # result, never a harness failure; data-quality flags are reported, not gated.
    any_error = any(isinstance(r, dict) and r.get("error") for r in results.values())
    return 1 if any_error else 0


def _maybe_plot(out_dir: str) -> None:
    """Lazy, never-blocking invocation of results/plots.py."""
    try:
        import importlib.util
        plots_path = os.path.join(_REPO_ROOT, "results", "plots.py")
        if not os.path.exists(plots_path):
            print("  plots: results/plots.py not found; skipped.")
            return
        spec = importlib.util.spec_from_file_location("kvqbench_plots", plots_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        made = mod.render_all(out_dir)
        if made:
            print(f"  plots: wrote {len(made)} figure(s) to {out_dir}")
        else:
            print("  plots: nothing rendered (matplotlib missing or no data).")
    except Exception as exc:  # pragma: no cover - optional
        print(f"  plots: skipped ({type(exc).__name__}: {exc})")


if __name__ == "__main__":
    raise SystemExit(main())
