# Adding a quantization method to kvqbench

Every method is a `Quantizer` subclass registered in
`kvqbench/methods/__init__.py`. Once registered, it is picked up automatically by
the experiments and the leaderboard — no experiment code changes are needed
(though curated default lists in exp1/exp2/exp4 can be extended; exp3 already
sweeps the full registry).

## 1. The `Quantizer` contract (`kvqbench/methods/base.py`)

A method operates on K, V tensors of shape `[B, Hkv, T, D]` and implements:

```python
class MyMethod(Quantizer):
    name = "mymethod"          # short registry id (unique)
    fidelity = "approximate"   # "faithful" if it numerically matches the paper/ref
    deltas = {                 # required iff approximate: where it diverges
        "short_key": "human-readable description of the simplification",
    }

    def quantize(self, K, V) -> dict: ...          # -> packed state dict
    def dequantize(self, state) -> (K_hat, V_hat): # reconstruct, ORIGINAL frame/shape/dtype
    def bits_per_element(self, K, V) -> float: ...  # nominal bit budget
```

The base default `fidelity` is **`"approximate"`** — a method must *explicitly*
claim `"faithful"`, so an un-annotated method is never silently over-claimed.

## 2. Three regions + the universal state header

The cache is split into `sink` (fp16) + quantized body + `residual` (fp16). Use
the base helpers so your method only quantizes the dense body:

```python
sink_s, body, res_s, n_sink, n_body, n_res = self._split(X)
st = self._make_state_header(sink_s, res_s, n_body, X.dtype, bits)
# ... add your packed codes / scales to st ...
return self._join(sink_s, body_hat, res_s)   # in dequantize
```

Handle the two universal early-returns (mirror the existing methods):

- **passthrough** (`bits >= 16`, via `is_passthrough_bits(bits)`): store the body
  verbatim under `st["passthrough"]`, set `st["packed"] = None`. This makes the
  16-bit round-trip MSE exactly 0 — a data-quality gate.
- **empty body** (`n_body == 0`): set `st["packed"] = None`.

`self._dequant_prologue(st)` returns the joined tensor for both cases (or `None`
to continue) — call it first in every dequant path.

## 3. Low-bit packing (`kvqbench/common.py`)

- `pack_lowbit(codes_uint8, bits)` / `unpack_lowbit(p, bits, numel)` — pack
  integer codes in `[0, 2^bits-1]` along the **last** dim; that dim must be
  divisible by `8 // bits` (pad ragged blocks up to a multiple, store the true
  length, trim on unpack — see `kitty.py`).
- `rtn_quant_asym(x, bits, dim)` / `rtn_dequant` — asymmetric affine RTN.
- `rtn_quant_unsigned(x, bits, dim)` — zero-point-free RTN for non-negative
  magnitudes (e.g. PolarQuant's radius).
- `lloyd_max_codebook(bits)` / `lloyd_max_quantize(x, bits)` — Gaussian-optimal
  scalar quantizer (e.g. TurboQuant, after a rotation).
- `hadamard_matrix(D)` / `apply_hadamard(x, H)` — orthonormal rotation (its own
  inverse; apply twice to undo).
- Store aux (scales/zeros) as fp16 for exact round-trip; account the budget with
  `rtn_aux_bits(group_size, n_scales)` in `bits_per_element`.

## 4. Fidelity labelling

- `fidelity = "faithful"` only if the implementation numerically matches the
  paper / a vendored reference. Otherwise `"approximate"` with a `deltas` dict
  whose values name each simplification (these appear in `summary.json` and the
  fidelity table). Be honest: if a build drops a method's *defining* mechanism,
  it should not claim the method's name (see TurboQuant in `PAPERS.md`).
- Cite the source in `docs/PAPERS.md`.

## 5. Register it

```python
# kvqbench/methods/__init__.py
from .mymethod import MyMethod
REGISTRY = { ..., MyMethod.name: MyMethod }
__all__ = [ ..., "MyMethod" ]
```

## 6. Testing checklist

- `python -m py_compile kvqbench/methods/mymethod.py`
- Round-trip MSE **== 0 at `bits >= 16`** (passthrough) for K and V.
- Reconstruction MSE **monotonically non-increasing** as bits grow {2,3,4,8}.
- Empty-cache (`n_body == 0`) and sink/residual windows don't crash.
- `bits_per_element` is finite and in a sane range; `effective_bits_per_element`
  (measured from stored bytes in exp4) reflects the real packed size — don't store
  full-precision tensors in the state.
- A quick numpy port of the core math (monotonic-in-bits, near-exact at high bits)
  is a good torch-free sanity check before the GPU run.
