# kvarn_bench — tensor-level KV-cache quantization benchmark

A reproducible, **tensor/kernel-level** benchmark suite for **KVarN**
(*"Variance-Normalized KV-Cache Quantization Mitigates Decode-Time Error
Accumulation"*, Mueller et al., Huawei CSL, arXiv:**2606.03458**, code
`huawei-csl/KVarN`) and its baselines.

The suite reproduces the paper's **isolatable** claims — reconstruction error,
decode-time error accumulation, the magnitude-vs-direction outlier story, and
GPU throughput/memory — using only KV-cache tensors and attention. It does **not**
attempt the full-LLM autoregressive accuracy tables (MATH500/AIME24/HumanEval/…),
which require a vLLM backend and ~50 GPU-days and are therefore **out of scope**
(see *What is NOT covered* below).

Everything is **explicitly seeded**, runs on a single modest GPU (or CPU for a
smoke test), and emits both human-readable tables and machine-readable JSON with
a `matches_paper` rollup.

---

## The KVarN claim in one paragraph

Prior KV-quant methods (KIVI, QuaRot, KVQuant) are tuned in a *static*,
prefill-like setting, but under autoregressive **decoding** quantization errors
**accumulate**: once a token's K/V is quantized into the cache, every later step
attends over that corrupted entry, so error compounds with context length. The
paper shows the worst per-token key errors are overwhelmingly **magnitude**
(wrong per-token scale, `E_M`) rather than **direction** (`E_D`), and that
fixing them suppresses accumulation. KVarN's per-tile pipeline is:
**Hadamard rotation** (along head_dim, removes per-channel outliers, QuaRot
layout) → **VarN** (a Sinkhorn-like dual-axis log-domain std balancing computed
online from the tile, giving a per-token *and* a per-channel scale that equalize
variance along both axes, preserving per-token magnitude) → **asymmetric per-row
RTN** → **scale absorption** (fold the RTN scale+zero into the matching sinkhorn
axis so dequant costs one extra multiply/element). It inherits KIVI's
K-per-channel / V-per-token tiling and a three-region cache (S sink fp16 + 2-bit
body + R trailing fp16).

---

## The 8 methods

Registry id → class (`kvarn_bench/methods/__init__.py`):

| id            | class           | K granularity              | V granularity            | rotation | bits/elem (k2v2) |
|---------------|-----------------|----------------------------|--------------------------|:--------:|:----------------:|
| `fp16`        | `FP16Ref`       | none (identity)            | none (identity)          |   no     | 16.0             |
| `rtn_tensor`  | `RTNPerTensor`  | per-tensor asym RTN        | per-tensor asym RTN      |   no     | ~2.0             |
| `rtn_token`   | `RTNPerToken`   | per-token (wrong for K)    | per-token                |   no     | ~2.x             |
| `rtn_channel` | `RTNPerChannel` | per-channel (good for K)   | per-channel (wrong V)    |   no     | ~2.x             |
| `kivi`        | `KIVI`          | per-channel grouped        | per-token grouped        |   no     | 2.1875           |
| `quarot`      | `QuaRot`        | Hadamard(D) → RTN          | Hadamard(D) → RTN        |   yes    | ~2.x             |
| `kvquant`     | `KVQuant`       | per-channel + top-1% fp16  | per-token + top-1% fp16  |   no     | ~2.4 (mixed)     |
| `kvarn`       | `KVarN`         | Hadamard → VarN → per-row RTN | Hadamard → VarN → per-row RTN | yes | 2.25 (→2.3 reported) |

Documented simplifications (see `SPEC.txt` open_questions and method notes):
- **KVQuant** omits NUQ / Fisher sensitivity and pre-RoPE quantization
  (uniform + top-1% outlier only) — this **under-estimates** its published
  quality and is flagged as not fully isolatable.
- **Aux precision**: aux scales/zeros are stored **fp16** for exact round-trip
  numerics, while `bits_per_element` uses the paper's **FP8-scale + FP16-zp**
  accounting for the bit budget. Affects Exp4 memory accounting only.
- `bits >= 16` is an fp16 passthrough on every method → exact round-trip
  (MSE == 0), used as a sanity gate.

---

## The 4 experiments (all isolatable)

Each lives in `kvarn_bench/experiments/exp{N}_*.py` and exposes
`run(args, device) -> dict`.

| # | module                | reproduces            | what it measures |
|---|-----------------------|-----------------------|------------------|
| 1 | `exp1_reconstruction` | Tab.-style grid       | round-trip MSE vs bit-width {2,3,4,8,16}; per-token `E_M`/`E_D` decomposition; `E_M/E_T` at error quantiles; K-vs-V split. |
| 2 | `exp2_accumulation`   | **Fig.5** (headline)  | attention-output MAE/MSE/cosine-drift vs context length in *static* vs *pseudo-decode* regimes; signed `MAE_method − MAE_KIVI` gap and its slope. |
| 3 | `exp3_outliers`       | **Fig.1a/1b, Fig.8**  | per-token magnitude-diff density; `‖K_dq‖` vs `‖K‖` joint-density off-diagonal mass; `E_M/E_T` at top quantiles; per-channel max/RMS incoherence pre/post Hadamard. |
| 4 | `exp4_throughput`     | **Fig.6, Fig.11**     | quantize latency vs context; dequant latency (16 heads × D=128 × G=128), KIVI vs KVarN gap (≤1.4%); bits/element + peak memory; Sinkhorn-iters convergence-vs-cost. |

### Mapping results → paper figures

- **Exp1** → the reconstruction grid and the "errors are magnitude, >98% in K"
  claim (Fig.1a). Reference anchor: KIVI 2-bit MSE ≈ 0.6650 on Qwen3-4B.
- **Exp2** → **Fig.5a** (MAE-vs-context curves), **Fig.5b/c** (KVarN−KIVI gap and
  its derivative). Qualitative shape: MAE rises ~0.08 → ~0.18 over 0–30k; KIVI
  worst, KVarN best, gap **widens** with length; static < accumulated.
- **Exp3** → **Fig.1b** (magnitude-diff density: KVarN tight at 0, KIVI heavy-
  tailed), **Fig.8** (joint `‖K_dq‖` vs `‖K‖` density off-diagonal mass), Fig.1a
  decomposition, and the Hadamard incoherence-reduction table.
- **Exp4** → **Fig.6** (VarN per-layer overhead, Sinkhorn-iter sweep), **Fig.11**
  (dequant KIVI vs KVarN latency, gap ≤1.4%), and the bits/element memory table.

The per-experiment JSON carries a `matches_paper` block; `run_all.py` reduces
these to a suite-wide rollup in `results/summary.json`.

---

## What is NOT covered (and why)

The fifth SPEC experiment — end-to-end accuracy on MATH500 / AIME24 / HumanEval /
IFEval / Line-Retrieval / NiaH, plus output-distribution KL-divergence (Fig.3) —
is **not isolatable** at the tensor level. It needs full autoregressive
generation with the quantizer wired into a model's attention KV path (vLLM
backend), three reasoning models, and ~50 GPU-days. It is intentionally omitted;
the tensor-level suite here validates the *mechanism* (reconstruction, outliers,
accumulation, cost) that those tables depend on.

---

## Data sources

`kvarn_bench/data.py`:

- **Synthetic (default, always available)** — `make_synthetic_kv` builds
  `[B, Hkv, T, D]` tensors with heavy-tailed per-token norms (lognormal σ=1.0) ×
  random unit directions, plus `outlier_channels` persistent K channels scaled by
  `channel_gain` (the per-channel outlier structure). V omits the channel
  outliers. Fully seeded.
- **Real (optional, `--real`)** — `capture_real_kv` does **one** HF forward pass
  of `Qwen/Qwen3-4B` (fallback `meta-llama/Llama-3.2-1B`), hooks `k_proj`/`v_proj`
  per layer, and returns stacked `[num_layers, Hkv, T, D]`. Requires
  `transformers`; **degrades gracefully** with a clear `RuntimeError` so the
  synthetic path always works.

---

## Running locally

```bash
# 0) install (torch + numpy; add optional extras as desired)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# optional: pip install transformers accelerate matplotlib

# 1) fast self-check (tiny shapes, seconds; CPU is fine)
python run_all.py --smoke

# 2) full synthetic run, all four experiments
python run_all.py --experiments 1,2,3,4 --out results/

# 3) also capture real KV (needs transformers + a model + VRAM)
python run_all.py --experiments 1,2,3,4 --real --out results/

# 4) render figures (needs matplotlib; never blocks the run)
python run_all.py --experiments 1,2,3,4 --plots
#   or standalone:
python results/plots.py results/
```

CLI flags (`run_all.py`): `--experiments 1,2,3,4` · `--smoke` · `--real` ·
`--device auto|cpu|cuda|cuda:N` · `--out results/` · `--seed N` · `--plots` ·
`--no-tables`. Outputs: `results/exp{N}_{synthetic|real}.json` and
`results/summary.json` (with the `matches_paper` rollup).

A modest GPU suffices for everything (an 8-head × 32768 × 128 fp16 K tensor is
~67 MB; 24 GB is comfortable). CUDA bf16/fp16 tensor cores matter only for the
Exp4 kernel timings; on CPU those numbers are recorded but flagged unreliable.

---

## Running on RunPod (RTX 4090)

**One command does everything** (create pod → sync → run → pull results → terminate):

```bash
# API key in $RUNPOD_API_KEY or ~/.runpod_key first, then:
scripts/run_on_runpod.sh                 # RTX 4090 secure cloud, full run, auto-terminate
scripts/run_on_runpod.sh --keep          # leave the pod up afterwards
scripts/run_on_runpod.sh --gpu "NVIDIA A100 80GB PCIe"
```

Results + figures land in `results/`. That's the recommended path. The pieces it
orchestrates, if you want to run them by hand:

- `scripts/runpod_ctl.py` — self-contained (stdlib-only) RunPod GraphQL CLI:
  `create` / `status <id>` / `ssh <id>` / `terminate <id>`. Reads the API key from
  `RUNPOD_API_KEY` or `~/.runpod_key` (**never** hardcoded), injects your public
  key from `remote/id_ed25519.pub`, and provisions an on-demand community-cloud
  1× **NVIDIA GeForce RTX 4090** with SSH exposed.
- `scripts/remote_run.sh` — runs **on the pod**: prints `nvidia-smi` + torch/CUDA
  versions, pip-installs `requirements.txt` (+ optional transformers/matplotlib),
  runs `python run_all.py --smoke`, then on success the full
  `--experiments 1,2,3,4` and `--real` if a model is reachable.

See **"Copy-paste: provision → run → pull → terminate"** at the bottom for the
exact local command sequence.

---

## Repo layout

```
qbench/
  run_all.py                     # harness CLI (this suite's entry point)
  requirements.txt
  README.md
  results/
    plots.py                     # optional matplotlib figures
    exp{N}_{synthetic|real}.json # written by run_all.py
    summary.json                 # matches_paper rollup
  scripts/
    remote_run.sh                # runs ON the pod
    runpod_ctl.py                # RunPod GraphQL control CLI (local)
  remote/
    id_ed25519, id_ed25519.pub   # SSH keypair for the pod (gitignored private)
  kvarn_bench/
    common.py                    # hadamard, packing, RTN, variance_normalize, metrics
    data.py                      # synthetic + real KV
    methods/                     # base ABC + 8 quantizers + registry
    experiments/                 # exp1..exp4, each run(args, device)->dict
    SPEC.txt                     # the benchmark spec (paper distillation)
```

---

## Reproducibility

All randomness derives from `--seed` (forwarded into every experiment); there is
no wall-clock or unseeded RNG. At `bits >= 16` every method round-trips to
MSE == 0; KVarN matches the reference `kvarn_store_tile`/`kvarn_dequant_tile`
path exactly (error 0.0) and VarN is byte-exact against the reference Sinkhorn.
Paper bit budgets are confirmed: `kvarn` k2v2 = 2.25, `kivi` k2v2 = 2.1875,
`fp16` = 16.0.
