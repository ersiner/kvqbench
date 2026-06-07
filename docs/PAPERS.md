# PAPERS.md — sources for kvqbench methods

Each method names the paper kvqbench draws from, its core algorithm, and the
deliberate simplification the tensor-level implementation takes. Fidelity is
declared on the `Quantizer` ABC (`fidelity` + `deltas`) and surfaced in every
run's `summary.json["method_fidelity"]`.

> Paper identities and arXiv ids below were established by a web-research pass
> and **independently re-verified against arxiv.org on 2026-06-07**: all three
> coverage-round ids (PolarQuant 2502.00527, TurboQuant 2504.19874, Kitty
> 2511.18643) resolve to the stated title/authors/algorithm, and the registry
> ids (KIVI/QuaRot/KVQuant/KVarN) check out. Note the **PolarQuant name
> collision** flagged below (2502.00527 Wu et al. vs the distinct 2502.02617).

---

## Methods added in the coverage round

### PolarQuant — registry id `polarquant` — `approximate`

- **Title:** *PolarQuant: Leveraging Polar Transformation for Efficient Key Cache
  Quantization and Decoding Acceleration*
- **Authors / venue:** Wu et al. (Songhao Wu, Ang Lv, …, Rui Yan) — NeurIPS 2025
- **arXiv:** [2502.00527](https://arxiv.org/abs/2502.00527) · code:
  https://github.com/ericshwu/PolarQuant
- **Core idea:** quantizes the post-RoPE **key** cache by splitting each key
  vector into consecutive 2-D pairs (the dims RoPE jointly rotates) and
  re-encoding each pair as `(radius, angle)`. Radius is quantized per pair-channel
  by min-max with **no zero-point** (`r ≥ 0`); angle **uniformly** over `[-π, π]`.
  This redistributes channel-wise outliers (which hit only one of the two paired
  dims) onto a smooth representation.
- **kvqbench simplification (`deltas`):** *v-quant* — canonical PolarQuant
  quantizes K only (V fp16); here V is also quantized (per-token RTN) so the method
  joins the shared bit-width sweep. *lut* — omits the decode-time LUT (a speed-only
  Cartesian remap; PolarQuant uses uniform angle bins, **not** a learned codebook).
- **⚠ Name collision:** a *different* paper, [2502.02617](https://arxiv.org/abs/2502.02617)
  (Han, Kacham, Karbasi, Mirrokni, Zandieh), is also titled "PolarQuant" and uses
  random preconditioning + a recursive polar transform. kvqbench implements the
  radius+angle-pairs-of-K method, **2502.00527 (Wu et al.)** — do not conflate.

### TurboQuant — registry id `turboquant` — `approximate`

- **Title:** *TurboQuant: Online Vector Quantization with Near-optimal Distortion
  Rate*
- **Authors / venue:** Zandieh, Daliri, Hadian, Mirrokni — ICLR 2026
- **arXiv:** [2504.19874](https://arxiv.org/abs/2504.19874)
- **Core idea:** a data-oblivious vector quantizer. Randomly rotates each vector
  (QR of an i.i.d. Gaussian) so coordinates become near-Gaussian and near-
  independent, then applies an **MSE-optimal per-coordinate Lloyd-Max** scalar
  quantizer (codebooks precomputed per bit-width). Its inner-product variant adds
  a 1-bit **QJL** transform on the residual for an *unbiased* dot-product estimate.
- **kvqbench simplification (`deltas`):** *rotation* — a deterministic
  Walsh-Hadamard rotation stands in for the QR-of-Gaussian random rotation (same
  near-Gaussian shaping in expectation). *qjl* — omits the 1-bit QJL residual
  (the reconstruction path doesn't need the unbiased inner-product estimator).
  The two load-bearing pieces — **rotation + Lloyd-Max codebook** — are kept (a
  grouped-clip+RTN build would *not* be TurboQuant).
- **Related:** QJL is the authors' prior work,
  [2406.03482](https://arxiv.org/abs/2406.03482) (AAAI 2025),
  https://github.com/amirzandieh/QJL.

### Kitty — registry id `kitty` — `approximate`

- **Title:** *Kitty: Accurate and Efficient 2-bit KV Cache Quantization with
  Dynamic Channel-wise Precision Boost*
- **Authors / venue:** Xia et al. (Haojun Xia, …, Shuaiwen Leon Song) — MLSys 2026
- **arXiv:** [2511.18643](https://arxiv.org/abs/2511.18643) · code:
  https://github.com/Summer-Summer/Kitty
- **Core idea:** algorithm-system co-design for mixed-precision 2-bit KV-cache.
  "Dynamic Channel-wise Precision Boost" quantizes the **key** cache to INT2 but
  boosts a small top fraction of channels (e.g. 12.5%/25%) to INT4. Channel
  importance is a runtime **magnitude** score `s_i = mean_t |x_{i,t}|` (mean
  absolute value, **not variance**). The value cache uses per-token quantization
  (with fp16 sink tokens + a recent local window). The system half decomposes each
  page into two unified-2-bit tensors for a page-centric layout + Triton kernels.
- **kvqbench simplification (`deltas`):** *layout* — omits the page-centric
  two-tensor unified-2-bit decomposition + Triton kernels (system-only,
  numerics-neutral; Kitty uses its own page layout, not vLLM's). In the shared
  bit-width sweep `low_bits` follows the swept width and `high_bits` is the next
  pack level up.

---

## Methods already in the registry

- **fp16** — identity / lossless reference (`faithful`).
- **RTN** (`rtn_tensor` / `rtn_token` / `rtn_channel`) — textbook asymmetric
  affine round-to-nearest at three granularities (`faithful`; no canonical paper).
- **KIVI** — per-channel-K / per-token-V grouped asymmetric RTN (`faithful`).
  arXiv:2402.02750.
- **QuaRot** — head-wise Walsh-Hadamard along head_dim on K **and** V + asymmetric
  groupwise RTN over head_dim (group=128) with a 0.95 clip ratio (`approximate`:
  deterministic Sylvester Hadamard, and cache-only so the offline V-rotation fusion
  and the Q-side rotation cancellation are not modeled). arXiv:2404.00456.
- **KVQuant** — data-driven non-uniform (NUQ) codebook + ~1% fp16 dense-and-sparse
  outliers, per-channel-K / per-token-V (`approximate`: unweighted-MSE codebook in
  place of the Fisher-sensitivity-weighted k-means; pre-RoPE quant omitted).
  arXiv:2401.18079.
- **KVarN** — *Variance-Normalized KV-Cache Quantization Mitigates Error
  Accumulation in Reasoning Tasks*, Müller et al., Huawei CSL, arXiv:2606.03458
  (June 2026).
  **Vendored** under `kvqbench/methods/kvarn/reference/`; the implementation is
  byte-exact to it (`faithful`).
