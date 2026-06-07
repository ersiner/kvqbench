# kvqbench — roadmap

Forward-looking expansion ideas. Nothing here is committed work yet; this is a
design note to pick up in a future session.

## Theme: output-impact-aware, calibration-free metrics

The current suite measures **raw reconstruction** (exp1) and **kernel cost** (exp4)
well, with exp2 (decode-time accumulation) and exp3 (outlier structure) partway
toward *"does the error matter."* Several methods stake their headline claims on a
layer the tensor-level harness doesn't fully capture:

- **KVarN**: *MSE-optimal ≠ end-to-end-optimal* — the worst ~5% of errors are a
  minority of MSE but a majority of end-to-end KL. (Validated indirectly: on exp3's
  top-5% magnitude-error metric KVarN is #1 by ~4×, yet it sits mid-pack on average
  reconstruction MSE — the default leaderboard ranks the objective KVarN sacrifices.)
- **TurboQuant**: near-optimal distortion-rate **and** an *unbiased* inner-product
  estimate (QJL) — the unbiasedness claim has no metric today.
- **KVQuant**: sensitivity-weighted (Fisher) importance — we can only do the
  calibration-free shape of this at tensor level.

**Hard constraint (neutrality):** every new dimension must be a *metric-layer*
addition computed from the existing `Quantizer` ABC round-trip + the shared
attention harness exp2 already builds — **no per-method code, no `if method == …`
branches**. A method that doesn't "do" the thing simply lands at the trivial value,
which is itself honest signal. None of these require touching the 11 quantizers.

---

## Primary (highest value)

### 1. Attention-distribution KL divergence  ⭐ recommended starting point
- **Covers:** KVarN's Fig.3 output-distribution KL; the "MSE is the wrong metric"
  thesis; the missing bridge from tensor-level fidelity toward end-to-end impact
  (without running the full model).
- **Metric:** with `a_ref = softmax(q·Kᵀ/√d)` and `a_q = softmax(q·K̂ᵀ/√d)`, report
  `KL(a_ref ‖ a_q)` (and reverse-KL) per method, per bit-width, per context. It
  weights the tail errors that average MAE/MSE flatten.
- **Slots into:** exp2 — it already builds `q·Kᵀ` and the softmax; this is a few
  lines next to the existing attention-output MAE.
- **Effort:** low.

### 2. Inner-product (attention-logit) bias + variance
- **Covers:** TurboQuant/QJL's *unbiased dot-product* claim, which no current metric
  tests.
- **Metric:** split the existing diagnostic logit error into **bias** (mean signed
  `q·k̂ − q·k`) and **variance**. Since `MSE = bias² + variance`, unbiased-but-noisy
  (QJL-style) vs biased-but-tight (asymmetric RTN, KVarN scale-absorption) methods
  look identical today and separate cleanly here.
- **Slots into:** exp2 (already computes a diagnostic logit MSE).
- **Effort:** low.

### 3. Attention-weighted (importance-weighted) reconstruction error
- **Covers:** the calibration-free, gradient-free stand-in for KVQuant's Fisher
  sensitivity AND KVarN's "which errors matter" — the honest tensor-level version of
  the sensitivity weighting we explicitly could NOT reproduce for KVQuant's codebook.
- **Metric:** weight each token's K/V reconstruction error by its actual attention
  mass; rewards methods that protect high-attention tokens.
- **Slots into:** exp1 or exp2.
- **Effort:** low–medium.

These three form one coherent move: from *raw reconstruction* → *output-impact-aware*
ranking, all neutral, all per-method.

---

## Secondary (cheaper / narrower)

- **Accumulation slope** — exp2 already sweeps context; report `d(error)/d(context)`
  as a scalar. Tests KVarN's "advantage widens with length" as a per-method number.
- **Reconstruction bias** — mean signed error per token; reveals systematic shifts
  MSE hides (relevant to TurboQuant unbiasedness and KVarN scale-absorption).
- **Codebook-generalization gap** — fit the data-driven codebook on batch A, apply to
  batch B; report the in-sample vs cross-batch reconstruction delta. Methods without
  learned params score ~0 (still valid neutral signal); surfaces overfit risk in
  KVQuant-NUQ / TurboQuant and tests the calibrated-vs-calibration-free distinction.
- **Group-size / bit-width sensitivity sweep** — generalizes KIVI's group-size
  ablation to every grouped method.

---

## Notes / guardrails

- Keep everything **tensor-level** (no full-model inference) to preserve the stated
  scope; KL/inner-product/attention-weighting are all single-attention-layer, so they
  stay in-scope while moving closer to the claims.
- Surface new metrics in the **per-metric leaderboard** (`leaderboard.json` +
  `summary.json["rankings"]`) the same way exp1/exp2/exp4 metrics already are — no
  privileged method, no collapsed single winner.
- Re-validate on RunPod (synthetic + real Qwen3-4B) since any new attention-harness
  metric is number-producing; the exp2 harness already runs both.
- Suggested first slice: **#1 (attention KL)** + **#2 (logit bias/variance)** — they
  share exp2's existing softmax/`q·Kᵀ` machinery, so they land together cheaply.
