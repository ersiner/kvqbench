#!/usr/bin/env python3
"""publish_results.py — derive the committed, provenance-clean leaderboards.

Reads the per-experiment JSON a run leaves in a results directory and writes a
small, clearly-labeled set of machine-readable deliverables under
``<results>/published/``:

  leaderboard_synthetic.json   per-metric rankings + Pareto + data-quality, from
                               the SYNTHETIC exp1/exp2/exp4 grids.
  leaderboard_real.json        the same, from the REAL exp1/exp2/exp4 grids
                               (exp1 always emits a synthetic grid too, so the
                               real source is read explicitly -- see run_all).
  multi_seed_leaderboard.json  copied verbatim (synthetic 5-seed mean ± 95% CI).

This is intentionally derived (not a primary output) so the on-disk
``summary.json`` / ``leaderboard.json`` stay exactly what ``run_all.py`` writes:
the published files separate SYNTHETIC from REAL with single, labeled provenance
instead of the historical behavior where a ``--real`` run's exp2 silently mixed
into a synthetic summary. Torch-free: reuses run_all's pure-dict extractors, so it
runs on any machine from saved JSON (no GPU, no torch).

    python scripts/publish_results.py [results_dir]   # default: results/
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, Optional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import run_all  # torch-free to import (torch is pulled lazily only when running)

# Experiments that contribute to the neutral leaderboard (exp3 is diagnostic-only).
_LEADERBOARD_EXPS = (1, 2, 4)


def _load(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def _results_for(out_dir: str, suffix: str) -> Dict[str, Any]:
    """Assemble a ``{exp1, exp2, exp4}`` dict from ``exp{n}_{suffix}.json``."""
    results: Dict[str, Any] = {}
    for n in _LEADERBOARD_EXPS:
        res = _load(os.path.join(out_dir, f"exp{n}_{suffix}.json"))
        if res is not None:
            results[f"exp{n}"] = res
    return results


def _provenance(out_dir: str) -> Dict[str, Any]:
    """Small run fingerprint from whichever summary the run left behind."""
    summ = _load(os.path.join(out_dir, "summary.json")) or {}
    env = summ.get("environment", {}) or {}
    return {
        "suite": "kvqbench",
        "scope": run_all._SCOPE_BANNER,
        "method_fidelity": summ.get("method_fidelity", {}),
        "environment": {
            k: env.get(k) for k in
            ("torch", "cuda_version", "gpu_name", "gpu_capability", "platform")
            if env.get(k) is not None
        },
        "note": "Derived by scripts/publish_results.py from per-experiment JSON. "
                "exp1/exp2/exp4 only (exp3 is diagnostic-only).",
    }


def _board(results: Dict[str, Any], source: str, prov: Dict[str, Any]) -> Dict[str, Any]:
    """One published leaderboard for a single (clean) data source."""
    return {
        **prov,
        "source": source,
        "rankings": run_all.build_leaderboard_rankings(results, source=source),
        "pareto": run_all.build_pareto(results, source=source),
        "data_quality": run_all.collect_data_quality(results),
    }


def publish(out_dir: str) -> int:
    out_dir = os.path.abspath(out_dir)
    pub_dir = os.path.join(out_dir, "published")
    os.makedirs(pub_dir, exist_ok=True)
    prov = _provenance(out_dir)

    written = []
    for source, suffix in (("synthetic", "synthetic"), ("real", "real")):
        results = _results_for(out_dir, suffix)
        if "exp1" not in results and "exp2" not in results:
            print(f"  ({source}: no exp{{1,2,4}}_{suffix}.json found, skipped)")
            continue
        board = _board(results, source, prov)
        path = os.path.join(pub_dir, f"leaderboard_{source}.json")
        run_all.write_json(path, board)
        n_metrics = sum(len(m) for m in board["rankings"].values() if isinstance(m, dict))
        dq = board["data_quality"]
        print(f"  wrote {os.path.relpath(path, _REPO_ROOT)}  "
              f"({n_metrics} metrics, data_quality all_passed={dq.get('all_passed')})")
        written.append(path)

    ms = _load(os.path.join(out_dir, "multi_seed_leaderboard.json"))
    if ms is not None:
        path = os.path.join(pub_dir, "multi_seed_leaderboard.json")
        run_all.write_json(path, ms)
        print(f"  wrote {os.path.relpath(path, _REPO_ROOT)}  (synthetic mean ± 95% CI)")
        written.append(path)

    print(f"[ok] {len(written)} published file(s) in {os.path.relpath(pub_dir, _REPO_ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(publish(sys.argv[1] if len(sys.argv) > 1 else "results/"))
