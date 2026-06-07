# kvqbench — representative results (snapshot)

A representative run of the tensor-level KV-cache quantization benchmark, kept as
an illustrative snapshot. **The authoritative, current output is produced by
`run_all.py`** into `results/leaderboard.json` + `results/summary.json` (per-metric
per-method rankings + data-quality flags + method fidelity); this page is a
human-readable digest of one seeded run.

> **Snapshot caveat.** These numbers are from a pre-reframe run on synthetic and
> real K/V. Some metrics change under the current benchmark settings (exp2 reports
> the gap to **fp16** rather than to KIVI; exp3 sweeps all methods rather than
> KVarN-component ablations; multi-seed mean±CI is reported per metric). Re-run
> `run_all.py` for current figures.

- **Hardware (this snapshot):** 1× NVIDIA RTX 4090 (24 GB, sm_89) on RunPod,
  torch 2.4.1+cu124, transformers 4.57.6.
- **Origin:** the suite began as a reproduction of *"KVarN: Variance-Normalized
  KV-Cache Quantization Mitigates Error Accumulation in Reasoning Tasks"*
  (arXiv:2606.03458, Muller, Bich, Boretti, Chang, Zhuang, Cavigelli — Huawei CSL)
  and is now a neutral benchmark. KVarN is ported from the shipped
  `huawei-csl/KVarN` source, vendored under `kvqbench/methods/kvarn/reference/` and
  cross-checked byte-for-byte (VarN clamps `std∈[1e-3,1e3]`, `log-scale∈[-0.3,10.0]`,
  16 iters, column-then-row, best-so-far).

## Scope

Tensor-level metrics only — reconstruction error, decode-time error accumulation,
token-scale outlier structure, and kernel cost / memory. End-to-end accuracy
(MATH500 / AIME24 / HumanEval) is **out of scope** (needs full autoregressive
decoding with the quantizer wired into attention). See `README.md`.

## Methods (`kvqbench/methods/`)

| name | K quant | V quant | rotation | fidelity |
|---|---|---|---|---|
| `fp16` | identity (lossless ref) | identity | – | faithful |
| `rtn_tensor` | 1 scale, whole tensor | same | – | faithful |
| `rtn_token` | per-token (over D) | per-token | – | faithful |
| `rtn_channel` | per-channel (over T) | per-channel | – | faithful |
| `kivi` | per-**channel**, grouped (g32 & g128) | per-**token**, grouped | – | faithful |
| `quarot` | Hadamard(D) → per-channel RTN | Hadamard(D) → per-token RTN | ✓ | approximate |
| `kvquant` | per-channel + top-1% fp16 outliers | per-token + outliers | – | approximate (uniform; NUQ/Fisher omitted) |
| `kvarn` | Hadamard → dual-axis VarN → per-row RTN → scale absorption | mirror (per-token row) | ✓ | faithful |

All quantizers share one interface (`quantize` / `dequantize` /
`quantize_dequantize` / `bits_per_element`), run vectorized on GPU, and are exact
at `bits=16`.

## Results (one seeded run)

Each experiment runs on **synthetic** K/V (heavy-tailed per-token norms + injected
persistent per-channel K outliers) and on **real** K/V captured from one Qwen3-4B
forward pass (post-RoPE cache from `past_key_values`).

### Exp 1 — reconstruction error vs bit-width  ·  `reconstruction_vs_bits.png`

K-reconstruction MSE decreases monotonically with bit-width for every method; at
`bits=16` all round-trips are exact (~0) — both are data-quality gates. At
**2-bit**, K-MSE (lower = better):

| method | synthetic | real (Qwen3-4B) |
|---|---|---|
| `kvarn` | 0.046 | 0.287 |
| `kivi_g32` | 0.047 | 0.139 |
| `kivi_g128` | 0.156 | 0.204 |
| `quarot` | 0.083 | 0.996 |
| `kvquant`* | 0.030 | 0.462 |
| `rtn_tensor` | 0.129 | 7.38 |

\*KVQuant keeps 1% of values in fp16 (mixed precision, +~0.1 bits) — not a
like-for-like uniform budget. Rankings differ between synthetic and real data and
between K-MSE and other metrics; the leaderboard reports each metric separately
rather than collapsing to one winner.

### Exp 2 — error accumulation over decode steps  ·  `accumulation_vs_context.png`

Pseudo-decode: quantize each completed 128-token block, attend over the growing
quantized cache, measure attention-output drift vs fp16 as context grows. Example
(real Qwen3-4B): KIVI accumulated MAE rises 0.0107 → 0.0239 with context; KVarN
0.0050 → 0.0132. On the K-driven logit-MSE signal (synthetic, 2-bit): KIVI 90.5,
QuaRot 53.7, KVarN 5.9. On synthetic *attention-output* MAE the curves are closer
(that metric is dominated by V-quantization noise, which washes out K-side
differences). The data-quality control: the fp16 arm accumulates ~0 error.

### Exp 3 — token-scale outliers (magnitude vs direction)  ·  `magnitude_diff_density.png`

Per-token magnitude error `‖K_dq‖² − ‖K‖²` and its tail (real Qwen3-4B), by
KVarN-component variant (this experiment is currently a component ablation; it
becomes a full per-method sweep under the current settings):

| variant | mag-diff STD | excess kurtosis | top-5% E_M fraction |
|---|---|---|---|
| KIVI | 603 | 183 | 0.487 |
| Hadamard-only | 279 | 221 | 0.086 |
| VarN-only | 60 | 180 | 0.080 |
| KVarN-full | 52 | 38 | 0.023 |

The ablation shows Hadamard and VarN act on different structure (each alone leaves
a heavy tail; together the magnitude-error tail is smallest). Note: the KVarN
paper's ">98% of top-5% errors lie in K" holds on synthetic data (constructed with
dominant K outliers) but inverts on these real captures (top-5% errors are
V-dominated at 2-bit) — the split is sensitive to the K/V magnitude ratio and
group size.

### Exp 4 — kernel cost & memory  ·  `throughput_memory.png`

- **Memory:** KVarN 2.25–2.375 bits/elem (2-bit codes + two FP8 scales + FP16
  zero-point per 128-group), comparable to KIVI (2.19–2.25), ~7× smaller than fp16.
- **Dequant overhead:** in eager PyTorch the dual-scale costs an extra memory pass
  (4–18%); fused (`torch.compile`) the KVarN-vs-KIVI dequant overhead at realistic
  contexts is 0.55% @8k, 0.01% @16k, 0.16% @32k. Analytical bound: 0.78% = 1/128.
- **Sinkhorn/VarN convergence:** imbalance plateaus by ~iter 2–4 (the default 16
  iters is conservative).

## Reproduce it

```bash
# local quick self-check needs torch; full run on a CUDA GPU:
python run_all.py --smoke                                  # seconds, all methods/experiments
python run_all.py --experiments 1,2,3,4                    # full synthetic (contexts to 32k)
python run_all.py --experiments 1,2,3,4 --real --plots     # + real Qwen3-4B capture + figures
python run_all.py --report-only results/                   # re-render leaderboard, no torch

# on RunPod (provision → sync → run → pull → terminate):
scripts/run_on_runpod.sh --gpu "NVIDIA H100 80GB HBM3" --cloud SECURE
```

Results land in `results/` (`exp{1-4}_{synthetic,real}.json`, `summary.json`,
`leaderboard.json`, and the four PNGs). The ported KVarN algorithm is documented in
`kvqbench/methods/kvarn/reference/NOTES.md`.
