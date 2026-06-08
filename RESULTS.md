# kvqbench — results

Representative results from the neutral tensor-level KV-cache quantization
benchmark. The **authoritative, machine-readable** output is committed under
[`results/published/`](results/published/) — `leaderboard_synthetic.json`,
`leaderboard_real.json` (per-metric rankings + matched-budget Pareto +
data-quality + method fidelity, synthetic and real kept separate), and
`multi_seed_leaderboard.json` (synthetic mean ± 95% CI). This page is a
human-readable digest of one run.

- **Run:** 2026-06-08, 1× NVIDIA H100 80GB on RunPod (torch 2.4.1+cu124).
  Synthetic tables show the **5-seed mean ± 95% CI** (`multi_seed_runner.py`);
  real-KV (Qwen3-4B, `[36, 8, 8192, 128]`, 8192-token context) is a **single
  capture pass**. exp1 reconstruction/structure metrics are synthetic; the exp2
  attention metrics are reported on **both** synthetic (with CI) and real.
- **Scope:** tensor-level metrics only — reconstruction, decode-time error
  accumulation, outlier structure, kernel cost/memory. **No end-to-end accuracy.**
- **Data-quality:** all **7/7** gates pass — fp16 round-trip MSE == 0, every
  method exact at 16-bit, reconstruction MSE monotonic in bit-width, the fp16
  control accumulates ~0 attention-output error **and ~0 attention-distribution
  KL**, and a purely local-per-group method (`rtn_token`) shows a **byte-zero
  codebook-generalization gap** (neutrality sanity for the new transfer-test
  metric).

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

## Reconstruction — combined MSE at 2-bit (synthetic, lower better)

| rank | method | MSE — 5-seed mean ± 95% CI |
|---:|---|---|
| 1 | fp16 | 0.000 |
| 2 | turboquant | 0.0110 [0.0103, 0.0116] |
| 3 | kvquant\* | 0.0112 [0.0110, 0.0114] |
| 4 | quarot | 0.0199 [0.0183, 0.0215] |
| 5 | kitty | 0.0277 [0.0267, 0.0288] |
| 6 | kivi (g32) | 0.0281 [0.0275, 0.0288] |
| 7 | kvarn | 0.0301 [0.0285, 0.0316] |
| 8 | rtn_token | 0.0336 [0.0326, 0.0347] |
| 9 | polarquant | 0.0572 [0.0544, 0.0600] |
| 10 | rtn_channel | 0.0582 [0.0566, 0.0599] |
| 11 | kivi (g128) | 0.0831 [0.0772, 0.0890] |
| 12 | rtn_tensor | 0.0906 [0.0876, 0.0936] |

\*kvquant fits a data-driven NUQ codebook + ~1% fp16 outliers (COO-stored); its
effective budget is ~2.74 bits/elem (efficiency table) — a mixed-precision cost,
compared fairly in the matched-budget table. **Rankings differ on real data and
on the output-impact metrics below** — the leaderboard reports each metric
separately rather than collapsing to one winner.

## Output-impact-aware metrics (new)

These move from *raw reconstruction* toward *does the error matter*, all
calibration-free and single-attention-layer (no full-model inference), all
computed identically for every method through the `Quantizer` round-trip (item →
key map in [`docs/ROADMAP.md`](docs/ROADMAP.md)). They are **tail-sensitive by
design** — they up-weight the rare catastrophic errors that average MSE flattens —
so across independent synthetic draws they are **heavy-tailed**: they separate
*tail-protecting* methods as a **tier** more than they pin an exact order (note
the wide CIs). That heavy tail **is** the KVarN thesis: the worst ~5% of errors
dominate end-to-end KL, and MSE looks stable precisely because it averages them
away.

### Attention-distribution KL at 2-bit — `KL(a_ref ‖ a_q)` (lower better)

Synthetic (5-seed CI) vs real Qwen3-4B (single 8192-token pass):

| method | synthetic — mean [95% CI] | real Qwen3-4B |
|---|---|---:|
| fp16 | 0.000 | 0.000 |
| kivi | **0.027** [0.012, 0.041] | 1.32 |
| turboquant | 0.186 [0.035, 0.337] | 32.83 |
| kvarn | 0.191 [0.109, 0.272] | **1.035** |
| kitty | 0.229 [0.062, 0.396] | 1.305 |
| quarot | 0.643 [-0.005, 1.29] | 29.95 |
| rtn_token | 0.747 [0.349, 1.14] | 11.21 |
| polarquant | 1.533 [0.635, 2.43] | 35.35 |

The headline divergence is sharpest on **real** data: **KVarN is #2 on
attention-KL (1.04) while #4 on real reconstruction MSE (0.38)** — and the
rotation/codebook methods that are competitive on synthetic MSE collapse on the
output metric (`turboquant` #2 on synthetic MSE → **#7 on real attention-KL**,
32.8). On synthetic the tail-protecting methods (kivi, kvarn, kitty, turbo)
cluster low with overlapping CIs while rtn/quarot/polar sit high — tier
separation, not a clean rank. Forward and reverse KL agree on the tiers
(`attn_kl_rev` in the JSON).

### Inner-product (logit) bias + variance at 2-bit (synthetic, 5-seed CI)

The logit error `q·k̂ − q·k` splits as `MSE = bias² + variance`:

| method | \|bias\| | variance | bias share (`bias²/MSE`) |
|---|---:|---:|---:|
| quarot | 0.003 | 2.6 | 4.9e-6 |
| turboquant | 0.009 | 1.7 | 4.7e-5 |
| rtn_token | 0.027 | 6.7 | 1.1e-4 |
| kvarn | 0.035 | 4.9 | 3.0e-4 |
| kivi | 0.050 | 72.4 | 6.3e-5 |
| kitty | 0.060 | 23.5 | 1.6e-4 |
| polarquant | 0.086 | 48.5 | 1.6e-4 |

The split now separates what a shared MSE could not. The **bias share is <0.03%
for every method** → at 2-bit on this data inner-product error is essentially
*all variance, ~no systematic bias* — the "unbiased dot product" property is
broadly held, and methods differ in **variance** (noise). `quarot`/`turboquant`
(rotation → near-Gaussian coordinates) have both the lowest bias and lowest
variance, consistent with the QJL/unbiasedness claim.

### Attention-weighted reconstruction at 2-bit (synthetic, 5-seed CI)

Per-token K error weighted by the attention mass each token receives, and the
focus ratio (weighted / plain; <1 ⇒ error avoids high-attention tokens):

| method | weighted K error | focus ratio |
|---|---:|---:|
| kivi | **7.2** | **0.40** |
| kitty | 163 | 18.9 |
| kvarn | 424 | 73 |
| turboquant | 459 | 242 |
| quarot | 815 | 249 |
| rtn_token | 1586 | 241 |
| polarquant | 1654 | 108 |

`kivi` is the standout — the only method whose error *avoids* high-attention
tokens (ratio < 1). For most methods the high-attention tokens (high-magnitude
keys) are exactly the hard-to-quantize ones, so the ratio is ≫1.

### Reconstruction (magnitude) bias at 2-bit (synthetic, 5-seed CI)

`|mean(‖K̂‖ − ‖K‖)|` per token — the systematic shrink/stretch MSE hides:

| rank | method | \|magnitude bias\| | | rank | method | \|magnitude bias\| |
|---:|---|---:|---|---:|---|---:|
| 2 | turboquant | 0.108 | | 8 | polarquant | 1.24 |
| 3 | kvquant | 0.122 | | 9 | **kvarn** | **1.28** |
| 4 | quarot | 0.205 | | 10 | rtn_channel | 1.67 |
| 5 | rtn_token | 0.211 | | 11 | rtn_tensor | 2.39 |
| 6 | kitty | 0.70 | | 12 | kivi (g128) | 2.69 |
| 7 | kivi (g32) | 1.23 | | | | |

A nuance the two bias metrics expose together: **KVarN has high raw K-magnitude
bias (1.28)** — its scale-absorption + variance-normalization deliberately
reshape per-token magnitudes — *yet its inner-product (logit) bias is near zero*
(table above). Biased in raw K-norm, unbiased where it matters for attention.

### Accumulation slope (synthetic, 5-seed CI)

`d(error)/d(context)` from the signed gap vs fp16. On synthetic data the slopes
are **near-zero / slightly negative** for `logit_mse` and `attn_kl` (CIs cross
zero) — the "advantage widens with length" effect does not appear strongly
without real long-context generation (a known limitation; see `SPEC.txt`
open-questions). The metric is in the leaderboard (`logit_mse_slope@bN`,
`attn_kl_slope@bN`, `attn_kl_rev_slope@bN`) for the real-data re-validation.

### Neutral structural detectors (synthetic, stable)

Unlike the tail-sensitive attention metrics, these are tight and clean:

- **Codebook-generalization gap** (in-sample vs cross-batch transfer): exactly
  **0** for every purely local-per-group method (`rtn_token`, `kivi`, `quarot`,
  `kvarn`, `turboquant`), and positive only for methods carrying a token-global
  statistic or learned codebook (`rtn_channel` 0.076, `polarquant` 0.033,
  `rtn_tensor` 0.028, `kitty` 0.089; `kvquant`'s NUQ refit lands slightly negative,
  −0.07). The 0-gap of local methods is a data-quality flag (`< 1e-6`).
- **Group-size sensitivity** (combined-MSE CV across G ∈ {32,64,128,256}): exactly
  **0** for everything except the genuinely token-grouped `kivi` (0.42) and
  `kvarn` (0.31) — the only two methods whose reconstruction actually moves with
  the group-size knob.

Both are honest neutral signal: a method that doesn't "do" the thing lands at the
trivial value rather than being branched or skipped.

## Efficiency — effective bits/element & compression vs fp16 (exp4, measured bytes)

| method | effective bits/elem | compression × |
|---|---:|---:|
| rtn_tensor / rtn_channel | 2.00 | 8.0 |
| turboquant | 2.13 | 7.8 |
| kivi / quarot / rtn_token | 2.25 | 7.3 |
| kvarn | 2.38 | 7.1 |
| polarquant | 2.63 | 7.6 |
| kvquant | 2.74 | 6.1 |
| kitty | 3.38 | 6.8 |
| fp16 | 16.0 | 1.0 |

Measured from real packed tensor bytes (every method uses real low-bit packing,
not fake-quant), confirming honest compression.

## Matched-budget selector (lowest reconstruction MSE at ≤ budget bits/elem)

| budget (bits/elem) | best method | actual bpe | MSE |
|---:|---|---:|---:|
| 2.0 | — (none ≤ 2.0 once aux is counted) | — | — |
| 2.25 / 2.5 / 3.0 | turboquant | 2.06 | 0.0112 |
| 4.0 | kvquant | 3.61 | 0.0031 |
| 8.0 | kvquant | 4.61 | 0.0008 |

Compares at an equal *effective* budget rather than a nominal bit-width — the fair
way to rank mixed-precision methods. On synthetic data the rotation + Gaussian
Lloyd-Max codebook (turboquant) wins tight 2–3-bit budgets; kvquant's NUQ + outlier
side-store pulls ahead at 4–8 bits. Full frontier in `summary.json["pareto"]` /
`quality_vs_bits_pareto.png`.

## Decode-time accumulation — attention-output MAE @ last step, 2-bit (synthetic)

Accumulated to context t = 32768 (pseudo-decode), 5-seed mean ± 95% CI:

| rank | method | MAE |
|---:|---|---|
| 1 | fp16 | 0.000 |
| 2 | turboquant | 0.050 [0.031, 0.069] |
| 3 | kivi | 0.065 [0.029, 0.101] |
| 4 | kvarn | 0.066 [0.035, 0.096] |
| 5 | kitty | 0.072 [0.036, 0.107] |
| 6 | quarot | 0.074 [0.034, 0.114] |
| 7 | rtn_token | 0.088 [0.053, 0.123] |
| 8 | polarquant | 0.105 [0.065, 0.146] |

Gap vs fp16 (the lossless reference). The full-output MAE is V-confounded; the
K-driven `attn_kl` / `logit_mse` signals above isolate the attention-weight error
the paper's headline targets.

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

# regenerate the committed results/published/ leaderboards from saved JSON (no torch):
python scripts/publish_results.py results/
```

Outputs land in `results/` (`exp{1-4}_{synthetic,real}.json`, `summary.json` /
`summary_real.json`, `leaderboard.json` / `leaderboard_real.json`,
`multi_seed_leaderboard.json`, and the figures). The committed, provenance-clean
subset is in [`results/published/`](results/published/).
