# kvqbench — published machine-readable results

The committed, **provenance-clean** leaderboards behind [`RESULTS.md`](../../RESULTS.md).
Generated from one H100 run (2026-06-08, torch 2.4.1+cu124) by
[`scripts/publish_results.py`](../../scripts/publish_results.py), which reads the
per-experiment JSON and emits one cleanly-labeled file per data source — so
SYNTHETIC and REAL never mix in a single board.

| file | source | contents |
|---|---|---|
| `leaderboard_synthetic.json` | synthetic (`make_synthetic_kv`, 8-seed grid) | per-metric rankings + quality-vs-bits Pareto + data-quality flags + method fidelity. Includes the synthetic-only structural detectors (codebook-generalization gap, group-size sensitivity). |
| `leaderboard_real.json` | real Qwen3-4B (`[36, 8, 8192, 128]`, single 8192-token capture) | the same, from the real exp1/exp2/exp4 grids. |
| `multi_seed_leaderboard.json` | synthetic, 5 seeds | per-metric **mean ± 95% CI** (ranked by mean) from `multi_seed_runner.py`. |

Each `rankings[exp][metric]` carries `{direction, ranking:[{method, value, rank}]}`;
every metric ranks **all** methods that ran, with an explicit better-direction, no
privileged method. See [`docs/ROADMAP.md`](../../docs/ROADMAP.md) for the metric
key → meaning map.

**Provenance note.** A local `run_all.py` run still writes the full
`results/summary.json` + `results/leaderboard.json` (gitignored). Those reflect a
single invocation: a `--real` run now writes `summary_real.json` /
`leaderboard_real.json` rather than overwriting the synthetic ones. The files here
are the curated, separated subset kept in version control.

Regenerate (torch-free, from any saved `results/`):

```bash
python scripts/publish_results.py results/
```
