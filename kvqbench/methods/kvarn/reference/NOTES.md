# KVarN reference source — provenance & algorithm notes

## Provenance (REAL source, fetched verbatim)

- Repo: `github.com/huawei-csl/KVarN` — **reachable and real**.
  - GitHub API confirms: `id=1253187784`, `full_name=huawei-csl/KVarN`, `default_branch=main`,
    `language=Python`, `created_at=2026-05-29`, `pushed_at=2026-06-04`, `size≈41 MB`.
  - The repo is a **full fork of vLLM**. The KVarN method is NOT at the repo root as
    `sinkhorn.py` / `kvarn_store.py` — it is integrated into the vLLM tree. The real paths are:
    - `vllm/model_executor/layers/quantization/kvarn/__init__.py`  → saved as `kvarn__init__.py`
    - `vllm/model_executor/layers/quantization/kvarn/config.py`     → saved as `config.py`
    - `vllm/model_executor/layers/quantization/kvarn/sinkhorn.py`   → saved as `sinkhorn.py`
    - `vllm/v1/attention/backends/kvarn_attn.py`                    → saved as `kvarn_attn.py`
    - `vllm/v1/attention/ops/kvarn_decode.py`                       → saved as `kvarn_decode.py`
    - `vllm/v1/attention/ops/kvarn_store.py`                        → saved as `kvarn_store.py`
    - `vllm/v1/attention/ops/triton_kvarn_decode.py`               → saved as `triton_kvarn_decode.py`
    - `vllm/v1/attention/ops/triton_kvarn_sinkhorn.py`             → saved as `triton_kvarn_sinkhorn.py`
- Fetch method: `curl` against `raw.githubusercontent.com/.../main/<path>` (all HTTP 200).
  The `WebFetch` summarizer hallucinated a generic vLLM file listing and reported the wrong root
  paths; `curl` + GitHub API gave the ground truth used here. All 8 files are Apache-2.0 Python,
  saved byte-for-byte under `methods/kvarn/reference/`. **Nothing reconstructed from SPEC** — this is the
  real shipped code. (SPEC at `/Users/ersiner/dev/ai/qbench/kvqbench/SPEC.txt` agrees with it.)
- NOT a separate file: there is **no standalone packing util**. Packing/unpacking lives inside
  `kvarn_store.py` (`_pack_4bit`, `_pack_lowbit`) and `kvarn_decode.py` (`_unpack_4bit`).
- NOT fetched in detail (large, not core to the port): `kvarn_attn.py` (70 KB vLLM backend glue)
  and `triton_kvarn_decode.py` (47 KB Triton dequant kernel). `triton_kvarn_sinkhorn.py` WAS read
  and confirms the PyTorch sinkhorn semantics exactly.

## 1. variance_normalize (Sinkhorn / VarN) — `sinkhorn.py`

Authoritative single-tile signature: `variance_normalize(tile[R,C], iterations=16) -> (balanced, s_col[1,C], s_row[R,1])`
with the invariant **`balanced = tile / s_col / s_row`**.

- **Domain:** log space, accumulating `log(std)` (NOT variance). Source uses **std**, not var.
  (Paper Alg.1 writes `0.5*log(Var)` which is mathematically `= log(std)`; same thing.)
- **Iterations:** `_DEFAULT_ITERATIONS = 16` (config default; `KVARN_SINKHORN_ITERS` env override).
  Comment notes it "converges in practice by ~4 iters".
- **Alternation order per iteration:** COLUMN first, then ROW.
  - col: `col_std = cur.std(dim=0, keepdim=True)` → `log_s_col += col_std.log()` → recompute `cur`.
  - row: `row_std = cur.std(dim=1, keepdim=True)` → `log_s_row += row_std.log()` → recompute `cur`.
  - `cur = m / log_s_col.exp() / log_s_row.exp()` recomputed from the ORIGINAL `m` each time
    (accumulated in log space, not multiplicatively on `cur`).
- **std is sample std** (`torch.std` → Bessel/`ddof=1`). The Triton port reproduces this with
  `var * N/(N-1)` and `sqrt(max(., 0))`.
- **Clamps (exact constants):**
  - std clamp: `_CLIP_STD_MIN = 1e-3`, `_CLIP_STD_MAX = 1e3` (applied to the per-pass std before log).
  - log-scale clip: `_LOG_S_MIN = -0.3`, `_LOG_S_MAX = 10.0` (applied to accumulated `log_s_*`).
  - imbalance denom floor: `.clamp_min(1e-8)`.
- **Best-so-far selection** (handles non-monotone convergence): snapshot `(sc_best, sr_best)`
  taken BEFORE the loop (from the zero-init state), then updated whenever
  `imb <= imb_best` (note: **`<=`**, ties update). Final `balanced` uses the best snapshot, not the
  last iterate.
- **Imbalance metric** `_imbalance(tile)` — **std-based**, sum of two condition-number-like ratios:
  ```
  sc = tile.std(dim=-2)   # per-column std (reduce over rows)
  sr = tile.std(dim=-1)   # per-row    std (reduce over cols)
  imbalance = sc.amax()/sc.amin().clamp_min(1e-8) + sr.amax()/sr.amin().clamp_min(1e-8)
  ```
  A perfectly balanced tile → `imbalance == 2`.
- Batched variant `variance_normalize_batched(tiles[N,R,C])` is identical per-tile, with masked
  per-tile best-so-far (axes shift by +1: col=dim1, row=dim2).
- **Axis → semantic mapping** (from the module docstring):
  - K tile `[D, group]` (rows=channels, cols=tokens): `s_row`=per-channel, `s_col`=per-token.
  - V tile `[group, D]` (rows=tokens, cols=channels): `s_row`=per-token, `s_col`=per-channel.

## 2. K store path — `kvarn_store.py :: kvarn_store_tile_k`

Tile orientation: **`[D, group]`** = channels × tokens (KIVI K-axis), **already Hadamard-rotated**
by the caller (`(K @ H).T`; Hadamard is along head_dim, external cuBLAS GEMM).

1. `balanced, s_col_sinkhorn[1,G], s_row_sinkhorn[D,1] = variance_normalize(tile)`.
   Here `s_chan = s_row_sinkhorn [D,1]`, `s_tok = s_col_sinkhorn [1,G]`.
2. **Asymmetric per-ROW RTN** (`_asymmetric_rtn_per_row`, whole row = one group, no sub-grouping):
   - `qmax = (1<<bits)-1`; `lo = row min`, `hi = row max`;
   - `scale = ((hi-lo)/qmax).clamp_min(1e-10)`; `zp = lo` (zero-point = row minimum);
   - `q = clamp(round((tile-zp)/scale), 0, qmax)`. Per-row ⇒ **per-channel** for K.
3. **Scale absorption** — fold RTN scale+zero into the matching (per-channel) sinkhorn axis:
   - `s_col_K = (s_chan * rtn_scale).squeeze(-1)` → `[D]` (per-channel absorbed SCALE)
   - `zp_K    = (s_chan * rtn_zp).squeeze(-1)`    → `[D]` (per-channel absorbed ZERO)
   - `s_row_K = s_tok.squeeze(0)`                 → `[group]` (per-token sinkhorn, raw/untouched)
   So absorption goes into the **per-channel** axis for K; the per-token axis stays raw.
4. Pack `q` → `_pack_4bit` → `[D, group/2]` uint8.
- Stored aux as **fp16** (`s_col_K`, `zp_K`, `s_row_K`). `assert bits == 4` in this per-tile fn.
- Dequant identity (rotated frame): `out[r,c] = (q[r,c]*s_col_K[r] + zp_K[r]) * s_row_K[c]`.

## 3. V store path — `kvarn_store.py :: kvarn_store_tile_v`

Tile orientation: **`[group, D]`** = tokens × channels (KIVI V-axis), Hadamard-rotated (`V @ H`).

1. `balanced, s_col_sinkhorn[1,D], s_row_sinkhorn[G,1] = variance_normalize(tile)`.
   Here `s_chan = s_col_sinkhorn [1,D]`, `s_tok = s_row_sinkhorn [G,1]`.
2. Asymmetric per-ROW RTN (same fn) ⇒ **per-token** for V.
3. **Scale absorption into the per-TOKEN axis**:
   - `s_row_V = (s_tok * rtn_scale).squeeze(-1)` → `[group]` (per-token absorbed SCALE)
   - `zp_V    = (s_tok * rtn_zp).squeeze(-1)`    → `[group]` (per-token absorbed ZERO)
   - `s_col_V = s_chan.squeeze(0)`               → `[D]` (per-channel sinkhorn, raw/untouched)
4. Pack `q` → `_pack_4bit` → `[group, D/2]` uint8. Aux fp16.
- Dequant identity (rotated frame): `out[t,c] = (q[t,c]*s_row_V[t] + zp_V[t]) * s_col_V[c]`.

K vs V are mirror images: K absorbs into per-channel, V absorbs into per-token (each inherits its
KIVI axis). Both quantize per-row of their own oriented tile.

## 4. Low-bit packing convention — `kvarn_store.py` / `kvarn_decode.py`

- **values/byte = `PACK = 8 // bits`**. 4-bit → 2 values/byte; 2-bit → 4 values/byte.
- **Bit order = little-endian within the byte**: value at last-dim index `c` goes to
  byte `c // PACK` at bit shift `(c % PACK) * bits`.
  - `_pack_4bit`: `lo = q[...,0::2]` (even idx → **low nibble**), `hi = q[...,1::2]` (odd → high nibble),
    `byte = lo | (hi << 4)`.
  - `_pack_lowbit(q, bits)`: reshape last dim to `(C//PACK, PACK)`, then
    `out = sum_j q[...,j] << (j*bits)`. (bits=4 reduces to `_pack_4bit`.)
  - Requires `C % PACK == 0`.
- **Unpack** (`_unpack_4bit`): `lo = packed & 0xF`, `hi = (packed >> 4) & 0xF`,
  scatter `out[...,0::2]=lo`, `out[...,1::2]=hi`. (Triton decode kernel uses
  `byte=idx//PACK, shift=(idx%PACK)*bits` — matches.)
- **Bit-width caveat:** the public preset is **`kvarn_k4v2_g128` = key_bits 4, value_bits 2**, group 128.
  `_pack_lowbit` DOES support 2-bit (4/byte). But the *per-tile* pure-PyTorch entry points
  `kvarn_store_tile_{k,v}` hard-`assert bits == 4` ("Stage 3a only validates 4-bit; lower-bit
  follow-ups TBD") and call `_pack_4bit`. The bit-width-agnostic 2-bit path is exercised by the
  *batched* helpers `kvarn_store_tile_{k,v}_batch_from_sinkhorn`, which call `_pack_lowbit(q, bits)`.
  The RTN math (`qmax = 2^bits - 1`) is identical for any bit-width.
- Optional impl-only outlier clamp `_rtn_range`: env `KVARN_RTN_QUANTILE=q` (default off/empty);
  when `q>0` uses percentiles `[q, 1-q]` instead of min/max as the RTN range (used only in the
  batched helpers). Default behavior is plain min/max.

## 5. Three-region (sink / body / residual) layout — `config.py`

Per `KVarNConfig` (defaults): `head_dim=128`, `group=128` (must equal vLLM `block_size` —
one vLLM block = one KVarN tile per head), `sinkhorn_iters=16`.

- **SINK region:** `sink_tokens = 128` — the first N tokens per request stay **fp16, NEVER quantized**
  (env `KVARN_SINK_TOKENS`, default 128). This is KVarN's attention-sink block.
- **BODY region:** the quantized middle — completed 128-token tiles, key_bits/value_bits per element.
- **RESIDUAL / tail region:** the in-progress trailing partial block (`< group` tokens) is kept in
  fp16 in a "tail pool" side buffer, because a tile cannot be quantized until all `group` tokens
  exist. The pool holds **two fp16 blocks per request per layer**: the permanent sink block + the
  in-progress tail.
- `boundary_skip_layers = 0` by default (layer-level fp16 skipping is OFF; `sink_tokens` replaces it).
  Helper `get_boundary_skip_layers(num_layers, n=2)` exists (first-N + last-N layers) mirroring
  TurboQuant, but is not used by default.
- **Cache record byte layout** (per (block, head), single packed record, scales are tile-shared —
  no per-token slot):
  - K: `q_packed[D·group·key_bits/8]` ‖ `s_col_K[D]` fp16 ‖ `zp_K[D]` fp16 ‖ `s_row_K[group]` fp16
  - V: `q_packed[group·D·value_bits/8]` ‖ `s_col_V[D]` fp16 ‖ `s_row_V[group]` fp16 ‖ `zp_V[group]` fp16
  - `k_scale_bytes = (2·head_dim + group)·2`; `v_scale_bytes = (head_dim + 2·group)·2`.
  - `tile_bytes_aligned` = total rounded up to multiple of 8.
- **Aux precision:** shipped reference stores all scales/zeros **fp16** (`.to(torch.float16)`).
  (Paper App.D's bit-budget accounting assumes FP8 scales + FP16 zp → ~2.25→2.3 bits/elem; the code
  uses fp16. Use the paper's accounting for the bit-budget metric, fp16 for exact numerical
  round-trip reproduction. Affects only memory accounting, not reconstruction quality.)

## Quick port checklist (byte-exact targets)

- VarN: 16 iters, col-then-row, log(std) accumulation, std clamp [1e-3,1e3], log-scale clip
  [-0.3,10.0], best-so-far on `imb<=imb_best`, imbalance = colmax/colmin + rowmax/rowmin (std).
- Sample std (ddof=1). Recompute `cur` from original tile each sub-step.
- RTN: asymmetric, per-row, whole-row group, zp=row-min, scale=(max-min)/qmax clamp_min 1e-10, round-half.
- Absorption: K→per-channel axis, V→per-token axis; `out=(q*absorbed_scale+absorbed_zp)*other_scale`.
- Pack: little-endian within byte, PACK=8//bits, low index = low bits.
- Hadamard along head_dim is EXTERNAL to store/decode (H=H^T=H^-1; decode returns rotated frame).
- Regions: sink=128 fp16, body quantized, trailing partial block fp16.
- Public preset k4v2_g128; per-tile fns assert bits==4, batched fns are bit-generic.
