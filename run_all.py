#!/usr/bin/env python3
"""run_all.py — runnable harness for the kvarn_bench tensor-level suite.

Drives the four experiment modules in :mod:`kvarn_bench.experiments`, prints
clean human-readable summary tables (stdlib + torch only), and writes per-
experiment JSON plus a ``summary.json`` rollup carrying a ``matches_paper``
verdict.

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

# NOTE: ``torch`` and the ``kvarn_bench.experiments`` runner registry are
# imported LAZILY (inside the functions / code path that actually run
# experiments), so this module stays importable — and ``--help`` /
# ``--report-only`` stay usable — on a machine without torch installed.

# Valid experiment ids (kept torch-free so argparse / report-only never touch
# the experiments package). The id -> runner mapping is built lazily inside
# main()'s experiment-run branch (see _experiment_registry()).
EXPERIMENT_IDS: Tuple[int, ...] = (1, 2, 3, 4)


def _experiment_registry() -> Dict[int, Tuple[str, Callable[..., Dict[str, Any]]]]:
    """Build the id -> (module label, run callable) registry.

    Imported here (not at module top) because ``kvarn_bench.experiments`` pulls
    in torch transitively; only the experiment-RUN path needs it.
    """
    from kvarn_bench.experiments import (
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
def _print_matches_paper(mp: Any) -> None:
    """Print a matches_paper block: a labeled dict of leaves, or a bare scalar."""
    print("  matches_paper:")
    if isinstance(mp, dict):
        for k, v in mp.items():
            print(f"    {k}: {_fmt(v)}")
    else:
        print("    " + str(mp))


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
    print("  matches_paper: " + str(res.get("matches_paper", "")))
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
    headers = ["bits", "method", "acc_MAE@last", "static_MAE@last", "gap_vs_kivi@last"]
    rows: List[List[Any]] = []
    gaps = res.get("gap_vs_kivi", {})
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
    print("  matches_paper: " + str(res.get("matches_paper")))
    detail = res.get("matches_paper_detail", {})
    if isinstance(detail, dict):
        for k, v in detail.items():
            if k == "overall":
                continue
            if isinstance(v, (bool, str, int, float)):
                print(f"    {k}: {_fmt(v)}")


def _summary_exp3(res: Dict[str, Any]) -> None:
    stats = res.get("stats", {})
    headers = ["variant", "K_magdiff_iqr", "K_offdiag_mass", "K_EM/ET@top5%",
               "top5%_in_K"]
    rows: List[List[Any]] = []
    for vname, blk in stats.items():
        checks = blk.get("checks", {}) if isinstance(blk, dict) else {}
        rows.append([
            vname,
            checks.get("K_magnitude_diff_iqr"),
            checks.get("K_joint_offdiag_mass"),
            checks.get("K_em_fraction_top5pct"),
            checks.get("top5pct_count_fraction_in_K"),
        ])
    _print_table("Exp3 — token-scale outlier analysis (per variant)", headers, rows)
    inc = res.get("incoherence_reduction_factors_K", {})
    if inc:
        print()
        print("  Hadamard incoherence reduction (K), >1 == improved:")
        for k, v in inc.items():
            print(f"    {k}: {_fmt(v)}")
    print()
    _print_matches_paper(res.get("matches_paper", {}))


def _summary_exp4(res: Dict[str, Any]) -> None:
    mem = res.get("memory", {})
    headers = ["method", "paper_bpe", "eff_bpe", "compress_vs_fp16", "state_bytes"]
    rows: List[List[Any]] = []
    # memory is keyed by method name; the row dict carries no 'method' field, so
    # the dict key IS the method label.
    mem_items = list(mem.items()) if isinstance(mem, dict) else []
    for label, blk in mem_items:
        if not isinstance(blk, dict):
            continue
        rows.append([
            blk.get("method", label),
            blk.get("paper_bits_per_element"),
            blk.get("effective_bits_per_element"),
            blk.get("compression_vs_fp16_paper"),
            blk.get("state_bytes_total"),
        ])
    _print_table("Exp4 — memory / bits-per-element", headers, rows)

    # dequant KIVI-vs-KVarN gap: exp4 reports per-context dicts plus two scalars.
    # The headline "<=1.4%" number is the FUSED gap (KVarN dual-scale fused
    # dequant vs KIVI single-scale, both via torch.compile); max_gap_pct aliases
    # it. The full gap (incl. the inverse Hadamard, folded into the query in
    # deployment) is shown for reference only.
    deq = res.get("dequant_latency", {})
    gap = _safe(deq, "max_gap_pct_fused")
    if not isinstance(gap, (int, float)):
        gap = _safe(deq, "max_gap_pct")  # back-compat fallback
    gap_full = _safe(deq, "max_gap_pct_full")
    print()
    print("  dequant KVarN-vs-KIVI max gap (fused, Fig.11): " + _fmt(gap) +
          ("%" if isinstance(gap, (int, float)) else ""))
    print("  dequant KVarN-vs-KIVI max gap (full, incl. inverse Hadamard): " +
          _fmt(gap_full) + ("%" if isinstance(gap_full, (int, float)) else ""))
    print("  timing backend: " + str(_safe(res, "config", "timing_backend")))
    _print_matches_paper(res.get("matches_paper", {}))


_SUMMARY_PRINTERS: Dict[int, Callable[[Dict[str, Any]], None]] = {
    1: _summary_exp1,
    2: _summary_exp2,
    3: _summary_exp3,
    4: _summary_exp4,
}


# ---------------------------------------------------------------------------
# matches_paper rollup
# ---------------------------------------------------------------------------
def _matches_to_bool(mp: Any) -> Optional[bool]:
    """Best-effort reduction of an experiment's matches_paper to a single bool.

    * bool -> itself
    * dict -> all bool-valued leaves are True (ignores non-bool leaves)
    * str  -> True iff it contains no 'FAIL' token (exp1 emits a string verdict)
    * None/other -> None (unknown)
    """
    if isinstance(mp, bool):
        return mp
    if isinstance(mp, dict):
        bool_leaves = [v for v in mp.values() if isinstance(v, bool)]
        if not bool_leaves:
            return None
        return all(bool_leaves)
    if isinstance(mp, str):
        return "FAIL" not in mp.upper()
    return None


def build_rollup(results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Assemble the ``matches_paper`` rollup across all run experiments."""
    per_exp: Dict[str, Any] = {}
    verdicts: List[bool] = []
    for key, res in results.items():
        if not isinstance(res, dict) or res.get("error"):
            per_exp[key] = {"matches_paper": None, "ran": False,
                            "error": res.get("error") if isinstance(res, dict) else "missing"}
            continue
        mp = res.get("matches_paper")
        b = _matches_to_bool(mp)
        per_exp[key] = {"matches_paper": mp, "matches_paper_bool": b, "ran": True}
        if b is not None:
            verdicts.append(b)
    overall = bool(verdicts) and all(verdicts)
    return {
        "overall_matches_paper": overall,
        "n_experiments_with_verdict": len(verdicts),
        "n_experiments_passed": sum(1 for v in verdicts if v),
        "per_experiment": per_exp,
    }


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
        description="Run the kvarn_bench tensor-level KV-quantization suite.",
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
        help="Re-render summary tables + matches_paper rollup from already-saved "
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
             "exp1/exp2/exp4; exp3 is a fixed ablation set). Omit to use each "
             "experiment's curated default.",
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


def _print_rollup_table(rollup: Dict[str, Any], exp_ids: List[int]) -> None:
    """Render the matches_paper rollup table + headline (shared by run/report)."""
    print()
    print("=" * 72)
    print("ROLLUP — matches_paper")
    print("=" * 72)
    headers = ["experiment", "ran", "verdict"]
    rows = []
    per_exp = rollup.get("per_experiment", {}) if isinstance(rollup, dict) else {}
    for key in (f"exp{n}" for n in exp_ids):
        blk = per_exp.get(key, {}) if isinstance(per_exp, dict) else {}
        rows.append([key, blk.get("ran"), blk.get("matches_paper_bool")])
    _print_table("per-experiment paper-match verdict", headers, rows)
    print()
    print(f"  overall_matches_paper : {rollup.get('overall_matches_paper')}  "
          f"({rollup.get('n_experiments_passed')}/"
          f"{rollup.get('n_experiments_with_verdict')} with a verdict)")


def report_only(out_dir: str) -> int:
    """Re-render saved experiment tables + rollup from JSON, no torch / no run.

    Reuses the existing ``_SUMMARY_PRINTERS`` and rollup-table renderer; loads
    are individually guarded so a missing/partial file is skipped, never fatal.
    """
    out_dir = os.path.abspath(out_dir)
    print("=" * 72)
    print("kvarn_bench — REPORT-ONLY (re-render from saved JSON, no run)")
    print("=" * 72)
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

    # ----- matches_paper rollup ------------------------------------------
    # Prefer summary.json; fall back to suffix-specific summaries if present.
    rendered_rollup = False
    for fname in ("summary.json", "summary_synthetic.json", "summary_real.json"):
        path = os.path.join(out_dir, fname)
        if not os.path.exists(path):
            continue
        try:
            with open(path) as fh:
                summary = json.load(fh)
            rollup = summary.get("matches_paper", {}) if isinstance(summary, dict) else {}
            exp_ids = summary.get("experiments_run") if isinstance(summary, dict) else None
            if not exp_ids:
                exp_ids = list(EXPERIMENT_IDS)
            print()
            print(f"=== rollup from {fname} ===")
            _print_rollup_table(rollup, exp_ids)
            rendered_rollup = True
        except Exception as exc:
            print(f"  (rollup {fname} skipped: {type(exc).__name__}: {exc})")
    if not rendered_rollup:
        print()
        print("  (no summary*.json found to render a matches_paper rollup)")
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
    print("kvarn_bench — tensor-level KV-cache quantization suite")
    print("=" * 72)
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

    # Build the runner registry here (imports torch via kvarn_bench.experiments).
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

    # ----- rollup ---------------------------------------------------------
    rollup = build_rollup(results)
    summary = {
        "suite": "kvarn_bench",
        "mode": "smoke" if args.smoke else "full",
        "real": bool(args.real),
        "seed": args.seed,
        "experiments_run": exp_ids,
        "environment": env,
        "timings_sec": timings,
        "matches_paper": rollup,
    }
    summary_path = os.path.join(out_dir, "summary.json")
    write_json(summary_path, summary)

    _print_rollup_table(rollup, exp_ids)
    print(f"  summary written       : {summary_path}")

    # ----- optional plots -------------------------------------------------
    if args.plots:
        _maybe_plot(out_dir)

    # exit non-zero only on a hard crash, not on a paper-mismatch (mismatch is a
    # scientific result, not a harness failure).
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
        spec = importlib.util.spec_from_file_location("kvarn_plots", plots_path)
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
