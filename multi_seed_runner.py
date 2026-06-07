#!/usr/bin/env python3
"""multi_seed_runner.py — multi-seed mean +/- 95% CI for the kvqbench leaderboard.

Runs the single-seed experiment suite over N base seeds and aggregates each
leaderboard metric across seeds into mean +/- 95% CI, then ranks methods by mean.
This captures the run-to-run variance the single-seed ``run_all.py`` leaderboard
cannot. Quality metrics (exp1 reconstruction MSE, exp2 accumulation MAE) carry
real seed variance; efficiency metrics (exp4 bits/elem) are deterministic, so the
default targets exp1+exp2.

Each outer seed runs ONE synthetic draw (n_seeds=1) so the N outer seeds give N
independent samples; total work ~= N single-draw runs.

    python multi_seed_runner.py --n-seeds 5 --experiments 1,2 --out results/

Writes ``results/multi_seed_leaderboard.json`` and prints a per-metric CI table.
Reuses run_all's experiment registry, metric extraction, ranking and helpers, so
there is one source of truth for the metric definitions.
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
from typing import Any, Dict, List

import run_all  # torch-free to import; experiments pull torch lazily when run

# Two-sided 95% Student-t critical values by degrees of freedom (n-1); the
# nearest-not-smaller df is used for in-between sizes, falling back to the z value.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086,
        25: 2.060, 30: 2.042}


def _t_crit(n: int) -> float:
    df = n - 1
    if df <= 0:
        return 0.0
    if df in _T95:
        return _T95[df]
    for k in sorted(_T95):
        if df <= k:
            return _T95[k]
    return 1.96  # large-sample normal approximation


def _mean_ci(vals: List[float]) -> Dict[str, Any]:
    n = len(vals)
    mean = statistics.fmean(vals)
    if n < 2:
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "std": 0.0, "n": n}
    sd = statistics.stdev(vals)
    half = _t_crit(n) * sd / math.sqrt(n)
    return {"mean": mean, "ci_low": mean - half, "ci_high": mean + half,
            "std": sd, "n": n}


def aggregate(per_seed: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate a list of run_all.extract_metric_values() dicts into a CI table.

    Returns ``{exp: {metric: {direction, ranking:[{method, value(mean), rank,
    mean, ci_low, ci_high, std, n}]}}}`` -- ranked by mean, CI attached.
    """
    exps: Dict[str, Any] = {}
    for sv in per_seed:
        for exp, metrics in sv.items():
            em = exps.setdefault(exp, {})
            for metric, spec in metrics.items():
                mm = em.setdefault(
                    metric, {"higher_is_better": spec["higher_is_better"], "methods": {}}
                )
                for method, val in spec["values"].items():
                    if isinstance(val, (int, float)):
                        mm["methods"].setdefault(method, []).append(float(val))

    out: Dict[str, Any] = {}
    for exp, metrics in exps.items():
        out[exp] = {}
        for metric, mm in metrics.items():
            hib = mm["higher_is_better"]
            stats = {meth: _mean_ci(vals) for meth, vals in mm["methods"].items() if vals}
            means = {meth: s["mean"] for meth, s in stats.items()}
            ranking = run_all._rank(means, hib)  # [{method, value(=mean), rank}]
            for entry in ranking:
                s = stats[entry["method"]]
                entry.update(mean=s["mean"], ci_low=s["ci_low"],
                             ci_high=s["ci_high"], std=s["std"], n=s["n"])
            out[exp][metric] = {
                "direction": "higher" if hib else "lower",
                "ranking": ranking,
            }
    return out


def run(args: argparse.Namespace) -> Dict[str, Any]:
    """Run the selected experiments over N base seeds and aggregate to CI."""
    device = run_all.resolve_device(args.device)
    exp_ids = run_all._parse_experiment_ids(args.experiments)
    experiments = run_all._experiment_registry()
    methods = None
    if isinstance(args.methods, str) and args.methods.strip():
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    seeds = list(range(int(args.n_seeds)))
    per_seed: List[Dict[str, Any]] = []
    for s in seeds:
        # One synthetic draw per outer seed -> N independent samples for the CI.
        seed_args: Dict[str, Any] = {
            "smoke": args.smoke, "real": args.real, "seed": s,
            "out": args.out, "n_seeds": 1,
        }
        if methods is not None:
            seed_args["methods"] = methods
        print(f"[multi-seed] seed {s} ...")
        results: Dict[str, Any] = {}
        for n in exp_ids:
            modname, runner = experiments[n]
            try:
                results[f"exp{n}"] = runner(seed_args, device)
            except Exception as exc:
                import traceback
                print(f"[multi-seed] exp{n} seed {s} ERROR: {type(exc).__name__}: {exc}")
                results[f"exp{n}"] = {
                    "experiment": modname,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
        per_seed.append(run_all.extract_metric_values(results))

    return {
        "suite": "kvqbench",
        "multi_seed": True,
        "n_seeds": int(args.n_seeds),
        "seeds": seeds,
        "experiments_run": exp_ids,
        "scope": run_all._SCOPE_BANNER,
        "leaderboard_ci": aggregate(per_seed),
    }


def _print_ci(agg: Dict[str, Any], exp_ids: List[int]) -> None:
    print()
    print("=" * 72)
    print("MULTI-SEED LEADERBOARD — mean +/- 95% CI (ranked by mean)")
    print("=" * 72)
    any_metric = False
    for exp in (f"exp{n}" for n in exp_ids):
        metrics = agg.get(exp)
        if not isinstance(metrics, dict):
            continue
        for metric, blk in metrics.items():
            headers = ["rank", "method", "mean", "95% CI", "n"]
            rows = []
            for e in blk.get("ranking", []):
                ci = f"[{e.get('ci_low', float('nan')):.4g}, {e.get('ci_high', float('nan')):.4g}]"
                rows.append([e.get("rank"), e.get("method"), e.get("mean"), ci, e.get("n")])
            run_all._print_table(
                f"[{exp}] {metric} ({blk.get('direction')} is better)", headers, rows
            )
            any_metric = True
    if not any_metric:
        print("  (no metrics aggregated)")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="multi_seed_runner.py",
        description="Multi-seed mean +/- 95% CI for the kvqbench leaderboard.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--n-seeds", type=int, default=5, dest="n_seeds",
                   help="Number of base seeds (independent samples) to aggregate.")
    p.add_argument("--experiments", default="1,2",
                   help="Comma-separated experiment ids (default quality metrics 1,2).")
    p.add_argument("--methods", default=None,
                   help="Comma-separated registry method names (default: each "
                        "experiment's curated set).")
    p.add_argument("--smoke", action="store_true", help="Tiny shapes for a fast check.")
    p.add_argument("--real", action="store_true", help="Use real-KV capture.")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")
    p.add_argument("--out", default="results/", help="Output directory.")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    print("=" * 72)
    print("kvqbench — MULTI-SEED leaderboard")
    print("=" * 72)
    print("  " + run_all._SCOPE_BANNER)
    print(f"  n_seeds     : {args.n_seeds}")
    print(f"  experiments : {args.experiments}")
    res = run(args)
    path = os.path.join(out_dir, "multi_seed_leaderboard.json")
    run_all.write_json(path, res)
    _print_ci(res["leaderboard_ci"], run_all._parse_experiment_ids(args.experiments))
    print(f"  multi-seed leaderboard written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
