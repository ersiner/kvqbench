# kvqbench — results

Representative results from the neutral tensor-level KV-cache quantization
benchmark. The **authoritative, machine-readable** output is
`results/leaderboard.json` + `results/summary.json` (per-metric per-method
rankings, matched-budget Pareto, data-quality flags, method fidelity); this page
is a human-readable digest of one run.

- **Run:** point tables are single seed (0), synthetic K/V, 1× NVIDIA H100 80GB on
  RunPod (torch 2.4.1+cu124); the reconstruction table adds a 5-seed mean ± 95% CI.
  Real-KV (Qwen3-4B, `[36, 8, 8192, 128]`) results are also produced
  (`results/exp{1-4}_real.json`).
- **Scope:** tensor-level metrics only — reconstruction, decode-time error
  accumulation, outlier structure, kernel cost/memory. **No end-to-end accuracy.**
- **Data-quality:** all gates pass — fp16 round-trip MSE == 0, every method exact
  at 16-bit, reconstruction MSE monotonic in bit-width, fp16 control accumulates ~0.

## Methods (11) and fidelity

| method | fidelity | note |
|---|---|---|
| `fp16` | faithful | lossless reference |
| `rtn_tensor` / `rtn_token` / `rtn_channel` | faithful | RTN granularity ladder |
| `kivi` | faithful | per-channel-K / per-token-V grouped RTN |
| `quarot` | approximate | head-wise Hadamard on K&V → groupwise RTN over head_dim (0.95 clip) |
| `kvquant` | approximate | data-driven non-uniform **NUQ** codebook + ~1% fp16 dense-and-sparse |
| `kvarn` | faithful | Hadamard → dual-axis VarN → per-row RTN (vendored ref) |
| `polarquant` | approximate | per-pair polar K (radius+angle); V RTN |
| `turboquant` | approximate | Hadamard + Lloyd-Max codebook (no QJL) |
| `kitty` | approximate | magnitude-ranked mixed-precision K; V RTN |

Sources + per-method simplifications: [`docs/PAPERS.md`](docs/PAPERS.md). No method
is privileged; `approximate` numbers should be read alongside their deltas.

## Leaderboards (synthetic)

### Reconstruction — combined MSE at 2-bit (lower better)

| rank | method | MSE (seed 0) | multi-seed mean ± 95% CI (5 seeds) |
|---:|---|---:|---|
| 1 | fp16 | 0.000 | 0.000 |
| 2 | turboquant | 0.0093 | 0.0110 [0.0103, 0.0116] |
| 3 | kvquant\* | 0.0122 | 0.0112 [0.0110, 0.0114] |
| 4 | quarot | 0.0177 | 0.0199 [0.0183, 0.0215] |
| 5 | kitty | 0.0163 | 0.0277 [0.0267, 0.0288] |
| 6 | kivi (g32) | 0.0223 | 0.0281 [0.0275, 0.0288] |
| 7 | kvarn | 0.0276 | 0.0301 [0.0285, 0.0316] |
| 8 | rtn_token | 0.0291 | 0.0336 [0.0326, 0.0347] |
| 9 | polarquant | 0.0401 | 0.0572 [0.0544, 0.0600] |
| 10 | rtn_channel | 0.0305 | 0.0582 [0.0566, 0.0599] |
| 11 | kivi (g128) | 0.0542 | 0.0831 [0.0772, 0.0890] |
| 12 | rtn_tensor | 0.0675 | 0.0906 [0.0876, 0.0936] |

\*kvquant fits a data-driven non-uniform NUQ codebook and keeps ~1% of values in
fp16 (dense-and-sparse, COO-stored). Its effective budget is ~2.74 bits/elem (see
efficiency table) — a mixed-precision cost, compared fairly in the matched-budget
table. The NUQ codebook lifts it to a near-tie with turboquant at 2-bit and wins at
higher budgets. Rankings differ on real data and on other metrics — the leaderboard
reports each metric separately rather than collapsing to one winner.

### Efficiency — effective bits/element & compression vs fp16 (exp4, measured from stored bytes)

| method | effective bits/elem | compression × |
|---|---:|---:|
| rtn_tensor | 2.00 | 8.0 |
| rtn_channel | 2.00 | 8.0 |
| turboquant | 2.13 | 7.8 |
| kivi / quarot / rtn_token | 2.25 | 7.3 |
| kvarn | 2.38 | 7.1 |
| polarquant | 2.63 | 7.6 |
| kvquant | 2.74 | 6.1 |
| kitty | 3.38 | 6.8 |
| fp16 | 16.0 | 1.0 |

These are **measured** from real packed tensor bytes (every method uses real
low-bit packing, not fake-quant), confirming honest compression. kvquant stores its
~1% outliers as COO (flat int32 index + fp16 value), so its effective budget is
~2.74 — not the dense-bitmap inflation an earlier build reported.

### Matched-budget selector (lowest reconstruction MSE at ≤ budget bits/elem)

| budget (bits/elem) | best method | actual bpe | MSE |
|---:|---|---:|---:|
| 2.0 | — (none ≤ 2.0 once aux is counted) | — | — |
| 2.25 | turboquant | 2.06 | 0.0112 |
| 2.5 | turboquant | 2.06 | 0.0112 |
| 3.0 | turboquant | 2.06 | 0.0112 |
| 4.0 | kvquant | 3.61 | 0.0031 |
| 8.0 | kvquant | 4.61 | 0.0008 |

The matched-budget view compares at an equal *effective* budget rather than a
nominal bit-width — the fair way to rank mixed-precision methods. On this synthetic
data the rotation + Gaussian-optimal Lloyd-Max codebook (turboquant) wins the
tight 2–3-bit budgets, while kvquant's data-driven NUQ codebook pulls ahead once the
budget allows its outlier side-store (4–8 bits). The full Pareto frontier is in
`summary.json["pareto"]` / `quality_vs_bits_pareto.png`.

### Decode-time accumulation — attention-output MAE @ last step, 2-bit (lower better)

Single seed, synthetic, accumulated to context t=32768 (the pseudo-decode regime
where quantization error compounds across steps).

| rank | method | MAE |
|---:|---|---:|
| 1 | fp16 | 0.000 |
| 2 | kivi | 0.0588 |
| 3 | kvarn | 0.0659 |
| 4 | turboquant | 0.0675 |
| 5 | kitty | 0.0675 |
| 6 | quarot | 0.0766 |
| 7 | rtn_token | 0.0811 |
| 8 | polarquant | 0.1072 |

Gap is reported vs **fp16** (the lossless reference). Reconstruction MSE and
decode-time accumulation rank methods differently — different metrics reward
different designs, which is the point of a per-metric leaderboard.

## Diagnostics & deep-dive

`exp3` reports per-method token-scale outlier diagnostics (magnitude-diff density,
joint-density off-diagonal mass, incoherence pre/post Hadamard) for all methods.
The KVarN-component ablation (Hadamard-only / VarN-only / full) and exp4's
KVarN-vs-KIVI fused-dequant gap + Sinkhorn-convergence study are opt-in via
`run_all.py --kvarn-deepdive` (not part of the neutral leaderboard).

## Reproduce it

```bash
python run_all.py --smoke                              # seconds, all methods/experiments
python run_all.py --experiments 1,2,3,4 --plots        # full synthetic + figures
python run_all.py --experiments 1,2,3,4 --real --plots # + real Qwen3-4B capture
python multi_seed_runner.py --n-seeds 5 --experiments 1,2   # mean±CI leaderboard
python run_all.py --report-only results/               # re-render, no torch

# on RunPod (provision → sync → run → pull → terminate):
scripts/run_on_runpod.sh --gpu "NVIDIA H100 80GB HBM3" --cloud SECURE
```

Outputs land in `results/` (`exp{1-4}_{synthetic,real}.json`, `summary.json`,
`leaderboard.json`, `multi_seed_leaderboard.json`, and the figures).
