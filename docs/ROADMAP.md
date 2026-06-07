# kvqbench — roadmap

> **Status: SHIPPED.** Every item below is implemented as a *metric-layer*
> addition over the existing `Quantizer` round-trip + the shared attention
> harness — **no per-method code, no `if method == …` branches**. A method that
> doesn't "do" the thing lands at the trivial value (itself honest signal). All
> new primitives carry torch-free invariant tests in `tests/test_logic_numpy.py`,
> and every metric is surfaced in the per-metric leaderboard (`leaderboard.json` +
> `summary.json["rankings"]`), so it flows to both the single-run leaderboard and
> the multi-seed CI (`multi_seed_runner.py`).

## Theme: output-impact-aware, calibration-free metrics

The suite measures **raw reconstruction** (exp1) and **kernel cost** (exp4) well,
with exp2 (decode-time accumulation) and exp3 (outlier structure) partway toward
*"does the error matter."* These additions bridge tensor-level fidelity toward
end-to-end impact **without running the full model** — every one is a single
attention layer or a pure reconstruction statistic, so the stated tensor-level
scope is preserved.

Several methods stake their headline claims on a layer the raw harness didn't
capture: KVarN (*MSE-optimal ≠ end-to-end-optimal* — the worst ~5% of errors are
a minority of MSE but a majority of end-to-end KL), TurboQuant (an *unbiased*
inner-product / QJL estimate), KVQuant (sensitivity-weighted importance). The
metrics below give each claim a neutral number.

---

## What shipped — item → implementation → leaderboard key

### Primary

| # | metric | implementation | leaderboard key(s) |
|---|--------|----------------|--------------------|
| 1 | **Attention-distribution KL** `KL(a_ref ‖ a_q)` + reverse | `common.attention_kl`; exp2 `_drift_at` on logits at the genuine `1/√d` temperature | `attn_kl_last@bN`, `attn_kl_rev_last@bN` (+ slopes `attn_kl_slope@bN`, `attn_kl_rev_slope@bN`) |
| 2 | **Inner-product (logit) bias + variance** (`mse = bias² + variance`) | `common.bias_variance_decompose`; exp2 `_drift_at` on `q·k̂ − q·k` | `abs_logit_bias_last@bN`, `logit_var_last@bN`, `logit_bias_frac_last@bN` |
| 3 | **Attention-weighted reconstruction error** (importance = true attention mass) | `common.attention_weighted_mean`; exp2 `_drift_at` weights per-token K error by `a_ref` | `attn_wht_recon_k_last@bN`, `attn_wht_recon_ratio_last@bN` |

Primary #2 separates **unbiased-but-noisy** (QJL/TurboQuant — `bias≈0`, all error
is variance, `bias_frac→0`) from **biased-but-tight** (asymmetric RTN, KVarN
scale-absorption — systematic signed shift, `bias_frac` large), which a plain MSE
cannot tell apart. The bias-fraction / focus-ratio are `null` at ~0 error so the
lossless fp16 reference drops out of those rankings instead of winning
degenerately.

### Secondary

| metric | implementation | leaderboard key(s) |
|--------|----------------|--------------------|
| **Accumulation slope** `d(error)/d(context)` | exp2 gap-vs-fp16 `_slope` over `logit_mse` and both KL directions | `logit_mse_slope@bN`, `attn_kl_slope@bN`, `attn_kl_rev_slope@bN` |
| **Reconstruction bias** (mean signed error per token) | exp1 `_per_tensor_metrics`: elementwise `mean_signed_error` + per-token magnitude `mean_signed_norm_error` | `abs_norm_bias_K@bN` |
| **Codebook-generalization gap** (in-sample vs cross-batch) | exp1 `_codebook_generalization_gap`: token-axis concat transfer test | `codebook_generalization_gap@b2` |
| **Group-size sensitivity sweep** | exp1 `_group_size_sensitivity`: combined-MSE CV across G∈{32,64,128,256} | `group_size_sensitivity@b2` |

**Codebook-generalization gap (neutral design).** Fit every data-fit parameter on
the test batch `B` (in-sample), then re-quantize `concat[A, B]` along the *token*
axis for one independent foreign draw `A` and read the error on the `B` half
(cross-batch). Any **tensor-global** fit — a shared NUQ codebook, a per-channel
scale reduced over tokens — is now estimated on half-foreign data, while
per-token / per-group-**local** parameters for `B`'s tokens are byte-unchanged
(A's length is a multiple of every group size, so B's groups stay aligned). So
`rel_gap ≈ 0` for purely local methods (RTN-token, KIVI, QuaRot, KVarN — verified
by the `local_method_codebook_gap_zero` data-quality flag, `< 1e-6`) and positive
for methods carrying a learned codebook or a token-global statistic (KVQuant-NUQ,
RTN-channel). A ~0 value is honest neutral signal, not a penalty.

### Data-quality additions

- `exp2.fp16_accumulated_attn_kl_zero` — the lossless reference has ~0 attention
  divergence.
- `exp1.local_method_codebook_gap_zero` — a purely local-per-group method
  (`rtn_token`) shows a byte-zero cross-batch gap (neutrality sanity).

---

## Notes / guardrails (held)

- Everything stays **tensor-level** (no full-model inference): KL /
  inner-product / attention-weighting are single-attention-layer; reconstruction
  bias / codebook gap / group sweep are pure reconstruction statistics.
- No privileged method, no collapsed single winner: each metric ranks **all**
  methods that ran with an explicit better-direction.
- Re-validate on RunPod (synthetic + real Qwen3-4B) since the new
  attention-harness metrics are number-producing; the exp2 harness already runs
  both. The torch-free gate (`tests/test_logic_numpy.py`) pins the primitive math
  for local pre-flight.

## Possible future slices (not yet built)

- Per-token **reconstruction bias in the accumulated (decode-time) regime** as an
  exp2 complement to exp1's reconstruction-space bias.
- Reverse-direction codebook gap with a **distribution-shifted** foreign batch
  (vs the current same-distribution independent draw) to separate estimation
  optimism from genuine distribution-shift transfer.
- A bit-width sensitivity sweep alongside the group-size sweep.
