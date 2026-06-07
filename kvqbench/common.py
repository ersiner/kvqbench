"""kvqbench.common — shared numerical primitives.

Everything here is pure-torch, device-agnostic and batched/vectorized. No
python loops over tokens in any hot path; group operations use reshape+reduce.

Contents
--------
Hadamard
    hadamard_matrix(n)            normalized Sylvester Walsh-Hadamard [n,n]
    apply_hadamard(x, H)         rotate along the last (head_dim) axis
Low-bit packing
    pack_lowbit(q, bits)         8//bits values per uint8 byte, little-endian
    unpack_lowbit(p, bits, numel)
Round-to-nearest (asymmetric affine)
    rtn_quant_asym(x, bits, dim) -> (code, scale, zero)
    rtn_dequant(code, scale, zero)
Variance normalization (VarN / Sinkhorn) -- ported byte-exact from
methods/kvarn/reference/sinkhorn.py
    variance_normalize(M, iters=16)  accepts [R,C] or batched [N,R,C]
Metrics
    mse, relative_l2, mag_dir_decompose, cosine_drift,
    em_fraction_at_quantiles, attention
Accounting
    aux_bits(...) -- paper-style bits/element contribution of aux params
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

# ---------------------------------------------------------------------------
# Constants ported verbatim from methods/kvarn/reference/sinkhorn.py
# ---------------------------------------------------------------------------
_DEFAULT_ITERATIONS = 16
_CLIP_STD_MIN = 1e-3
_CLIP_STD_MAX = 1e3
_LOG_S_MIN = -0.3
_LOG_S_MAX = 10.0


# ===========================================================================
# Hadamard
# ===========================================================================
def hadamard_matrix(
    n: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Normalized Sylvester (Walsh-Hadamard) matrix of order ``n``.

    Built recursively in float64 from the 2x2 kernel, normalized by
    ``1/sqrt(n)`` so entries are ``+/- 1/sqrt(n)``. The result is symmetric and
    orthonormal, hence its own inverse: ``H == H.T`` and ``H @ H == I``.

    ``n`` must be a power of two (head_dim=128 satisfies this).

    Args:
        n:      matrix order (power of two).
        device: target device (default CPU).
        dtype:  output dtype (default fp32). Built in fp64 then cast.

    Returns:
        [n, n] tensor.
    """
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"hadamard_matrix requires n a power of two, got {n}")
    H = torch.ones((1, 1), dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat(
            [torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)],
            dim=0,
        )
    H = H / math.sqrt(n)
    out = H.to(dtype=dtype)
    if device is not None:
        out = out.to(device=device)
    return out


def apply_hadamard(x: torch.Tensor, H: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Apply a Hadamard rotation along the last (head_dim) axis.

    Computes ``x @ H`` where ``H`` is [D, D] with D == x.shape[-1]. Because the
    Sylvester Hadamard is symmetric and orthonormal, the same call inverts the
    rotation: ``apply_hadamard(apply_hadamard(x)) == x``.

    Args:
        x: [..., D] tensor.
        H: optional precomputed [D, D] matrix; built on x's device/dtype if None.

    Returns:
        [..., D] rotated tensor, same dtype as ``x``.
    """
    D = x.shape[-1]
    if H is None:
        H = hadamard_matrix(D, device=x.device, dtype=torch.float32)
    # Promote to fp32 for the matmul (bf16/fp16 Hadamard accumulation is lossy),
    # then cast back to the input dtype so the round-trip stays exact in fp32.
    orig_dtype = x.dtype
    out = x.to(torch.float32) @ H.to(device=x.device, dtype=torch.float32)
    return out.to(orig_dtype)


# ===========================================================================
# Low-bit packing  (matches methods/kvarn/reference kvarn_store/_pack_lowbit)
# ===========================================================================
def pack_lowbit(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack ``bits``-bit unsigned integer codes into uint8.

    ``PACK = 8 // bits`` values per byte. The value at last-dim index ``c`` lands
    in byte ``c // PACK`` at bit-shift ``(c % PACK) * bits`` (little-endian within
    the byte, low index = low bits). Matches the reference decode kernel's unpack
    convention exactly.

    Args:
        q:    integer tensor in ``[0, 2^bits - 1]``; last dim divisible by PACK.
        bits: one of {2, 3, 4, 8}. (3-bit is supported: PACK=2, packs 2 values
              into the low 6 bits of each byte, top 2 bits unused.)

    Returns:
        uint8 tensor of shape ``[..., C // PACK]``.
    """
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"pack_lowbit supports bits in {{2,3,4,8}}, got {bits}")
    pack = 8 // bits
    C = q.shape[-1]
    if C % pack != 0:
        raise ValueError(f"last dim {C} must be divisible by {pack} for {bits}-bit")
    mask = (1 << bits) - 1
    qq = (q.to(torch.uint8) & mask).reshape(*q.shape[:-1], C // pack, pack)
    out = qq[..., 0].clone()
    for j in range(1, pack):
        out = out | (qq[..., j] << (j * bits))
    return out.to(torch.uint8)


def unpack_lowbit(p: torch.Tensor, bits: int, numel: int) -> torch.Tensor:
    """Inverse of :func:`pack_lowbit`.

    Args:
        p:     uint8 packed tensor of shape ``[..., numel // PACK]``.
        bits:  one of {2, 3, 4, 8}.
        numel: the ORIGINAL (unpacked) last-dim length.

    Returns:
        uint8 tensor of shape ``[..., numel]`` with values in ``[0, 2^bits - 1]``.
    """
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"unpack_lowbit supports bits in {{2,3,4,8}}, got {bits}")
    pack = 8 // bits
    if numel % pack != 0:
        raise ValueError(f"numel {numel} must be divisible by {pack} for {bits}-bit")
    mask = (1 << bits) - 1
    p = p.to(torch.uint8)
    # vals[..., j] = (p >> (j*bits)) & mask ; then interleave back to length numel
    vals = torch.stack(
        [((p >> (j * bits)) & mask) for j in range(pack)], dim=-1
    )  # [..., numel//pack, pack]
    out = vals.reshape(*p.shape[:-1], numel)
    return out.to(torch.uint8)


# ===========================================================================
# Asymmetric affine RTN
# ===========================================================================
def rtn_quant_asym(
    x: torch.Tensor,
    bits: int,
    dim: Optional[Union[int, Sequence[int]]] = None,
    clip_ratio: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric affine round-to-nearest quantization.

    ``scale = (max - min) / (2^bits - 1)``, ``zero = round(-min / scale)``,
    ``code = clip(round(x/scale) + zero, 0, qmax)``. Dequant:
    ``x_hat = scale * (code - zero)`` (see :func:`rtn_dequant`).

    Reduction granularity is controlled by ``dim``:
        None  -> per-tensor (single scalar scale/zero over all elements)
        -1    -> per-token   (reduce over head_dim on [...,T,D])
        -2    -> per-channel (reduce over seq_len on [...,T,D])
        (a,b) -> reduce over multiple axes

    ``clip_ratio`` (default 1.0) implements QuaRot's constant clipping ratio:
    when ``clip_ratio < 1.0`` the reduced ``xmax``/``xmin`` are scaled by it
    BEFORE deriving scale/zero, shrinking the represented range so outliers
    saturate via the existing ``clamp(..., 0, qmax)``. This mirrors the official
    QuaRot asymmetric quantizer (``fake_quant/quant_utils.py``,
    ``find_params_per_token_groupwise``): ``xmax = amax * clip_ratio``,
    ``xmin = amin * clip_ratio``. With ``clip_ratio == 1.0`` (the default) the
    math is byte-identical to plain min/max RTN -- the multiply is skipped
    entirely so existing callers are unaffected.

    The returned scale/zero are broadcast-shaped (keepdim) against ``x``.

    Returns:
        (code float tensor in [0, qmax], scale, zero) all broadcastable to ``x``.
    """
    qmax = (1 << bits) - 1
    xf = x.to(torch.float32)
    if dim is None:
        xmax = xf.max()
        xmin = xf.min()
    else:
        dims = (dim,) if isinstance(dim, int) else tuple(dim)
        xmax = xf.amax(dim=dims, keepdim=True)
        xmin = xf.amin(dim=dims, keepdim=True)
    if clip_ratio != 1.0:
        xmax = xmax * clip_ratio
        xmin = xmin * clip_ratio
    scale = ((xmax - xmin) / qmax).clamp_min(1e-8)
    zero = torch.round(-xmin / scale)
    code = torch.clamp(torch.round(xf / scale) + zero, 0, qmax)
    return code, scale, zero


def rtn_dequant(
    code: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor
) -> torch.Tensor:
    """Inverse of :func:`rtn_quant_asym`: ``scale * (code - zero)``."""
    return scale * (code.to(scale.dtype) - zero)


def rtn_quant_unsigned(
    x: torch.Tensor, bits: int, dim: Optional[Union[int, Sequence[int]]] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unsigned (zero-point-free) RTN for NON-NEGATIVE ``x`` (a radius/magnitude).

    ``scale = amax(x) / (2^bits - 1)`` over ``dim``; ``code = clip(round(x/scale),
    0, qmax)``. Dequant is ``code * scale`` (no zero-point, since ``x >= 0``). Used
    by PolarQuant's per-channel radius quantization.

    Returns (code float in [0, qmax], scale) broadcastable to ``x``.
    """
    qmax = (1 << bits) - 1
    xf = x.to(torch.float32)
    xmax = xf.amax() if dim is None else xf.amax(dim=dim, keepdim=True)
    scale = (xmax / qmax).clamp_min(1e-8)
    code = torch.clamp(torch.round(xf / scale), 0, qmax)
    return code, scale


# ===========================================================================
# 1-D Lloyd / k-means scalar quantizers
#   _lloyd_1d            shared deterministic weighted-Lloyd core (grid + weights)
#   lloyd_max_codebook  N(0,1)-optimal centroids        (TurboQuant)
#   nuq_codebook        data-driven non-uniform LUT     (KVQuant NUQ signposts)
# ===========================================================================
def _lloyd_1d(
    grid: torch.Tensor,
    weights: torch.Tensor,
    levels: int,
    iters: int = 100,
    atol: float = 1e-8,
) -> torch.Tensor:
    """Deterministic 1-D weighted Lloyd iteration over a fixed ``grid``.

    Minimizes the ``weights``-weighted squared error of representing the mass on
    ``grid`` by ``levels`` centroids. Init = the ``levels`` even quantiles of the
    weighted CDF; then alternate nearest-centroid assignment (bucketize on the
    midpoints) and weighted-mean update, with an empty-cluster guard (a centroid
    claiming zero mass keeps its previous value) and an ``atol`` early stop. No
    randomness: bit-identical across runs on CPU; on CUDA the ``scatter_add_``
    accumulation order gives ULP-level run-to-run variation (immaterial -- erased
    by the fp16 codebook cast callers apply). ``grid``/``weights`` must be 1-D,
    equal length, fp64; returns sorted fp64 centroids on grid.device.

    Shared core of :func:`lloyd_max_codebook` (grid = dense linspace, weights =
    N(0,1) pdf) and :func:`nuq_codebook` (grid = histogram centers, weights =
    empirical counts).
    """
    dev = grid.device
    cdf = torch.cumsum(weights, dim=0)
    cdf = cdf / cdf[-1].clamp_min(1e-12)
    qs = (torch.arange(levels, dtype=torch.float64, device=dev) + 0.5) / levels
    idx = torch.searchsorted(cdf, qs.clamp(0.0, 1.0)).clamp(0, grid.numel() - 1)
    centroids = grid[idx].clone()
    for _ in range(iters):
        bounds = 0.5 * (centroids[1:] + centroids[:-1])    # [levels-1]
        assign = torch.bucketize(grid, bounds)             # [G] in [0, levels-1]
        sums = torch.zeros(levels, dtype=torch.float64, device=dev).scatter_add_(
            0, assign, grid * weights
        )
        cnts = torch.zeros(levels, dtype=torch.float64, device=dev).scatter_add_(
            0, assign, weights
        )
        new = torch.where(cnts > 0, sums / cnts.clamp_min(1e-12), centroids)
        if torch.allclose(new, centroids, atol=atol):
            centroids = new
            break
        centroids = new
    return torch.sort(centroids)[0]


# Cache: bits -> centroids[2^bits] (fp32, cpu). Computed once, deterministically.
_LLOYD_CACHE: Dict[int, torch.Tensor] = {}


def lloyd_max_codebook(bits: int) -> torch.Tensor:
    """Lloyd-Max centroids for ``N(0,1)`` at ``2^bits`` levels (cached, deterministic).

    After a rotation makes coordinates ~Gaussian, an MSE-optimal scalar quantizer
    for the normal beats uniform RTN -- this is TurboQuant's per-coordinate
    quantizer. Centroids are found by weighted Lloyd iteration on a fixed dense
    grid weighted by the Gaussian pdf (NO randomness -> identical across runs and
    devices). Returns a sorted fp32 tensor of length ``2^bits`` on CPU.
    """
    if bits in _LLOYD_CACHE:
        return _LLOYD_CACHE[bits]
    grid = torch.linspace(-6.0, 6.0, 8192, dtype=torch.float64)
    w = torch.exp(-0.5 * grid * grid)                      # unnormalized N(0,1) pdf
    out = _lloyd_1d(grid, w, 1 << bits, iters=100).to(torch.float32)
    _LLOYD_CACHE[bits] = out
    return out


def lloyd_max_quantize(x: torch.Tensor, bits: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x`` (assumed ~unit-scale Gaussian) to the nearest Lloyd-Max level.

    Returns (code index float in [0, 2^bits-1], centroids on ``x.device``). Dequant
    is ``centroids[code]``. The caller normalizes ``x`` to ~unit scale first and
    stores that scale.
    """
    centroids = lloyd_max_codebook(bits).to(x.device)
    bounds = 0.5 * (centroids[1:] + centroids[:-1])
    code = torch.bucketize(x.to(torch.float32), bounds)
    return code.to(torch.float32), centroids


def nuq_codebook(
    x: torch.Tensor, bits: int, nbins: int = 2048, iters: int = 50
) -> torch.Tensor:
    """Data-driven NON-UNIFORM codebook ("signposts") for KVQuant's NUQ.

    Fits ``2**bits`` centroids to the empirical distribution of ``x`` via the
    deterministic weighted-Lloyd core (:func:`_lloyd_1d`) over a fixed ``[-1, 1]``
    histogram. This is the calibration-free, *unweighted*-k-means stand-in for
    KVQuant's Fisher-sensitivity-weighted k-means: it recovers the NON-UNIFORM
    level placement (the feature KVQuant is named for) but not the sensitivity
    reweighting (which needs gradients on a calibration set -- a documented delta).

    ``x`` is expected pre-normalized to ``[-1, 1]`` (per-vector affine, sparse
    outliers already removed) so ONE shared LUT per tensor is meaningful -- matching
    the reference's single-signpost-LUT-per-layer design. No randomness (fixed grid,
    quantile init, fixed iters, empty-cluster guard); fully deterministic on CPU,
    ULP-level nondeterministic on CUDA (see :func:`_lloyd_1d`). On near-constant
    input the codebook may collapse to duplicate centroids -- harmless, since the
    LUT is index-addressed. Returns sorted fp32 centroids of length ``2**bits`` on
    ``x.device``.
    """
    levels = 1 << bits
    xf = x.detach().to(torch.float32).reshape(-1).clamp(-1.0, 1.0)
    edges = torch.linspace(-1.0, 1.0, nbins + 1, device=xf.device, dtype=torch.float32)
    grid = (0.5 * (edges[1:] + edges[:-1])).to(torch.float64)        # bin centers [nbins]
    if xf.numel() == 0:                                              # degenerate: even spread
        sel = torch.linspace(0, nbins - 1, levels, device=grid.device).round().long()
        return grid[sel].to(torch.float32).to(x.device)
    assign = torch.bucketize(xf, edges[1:-1]).clamp(0, nbins - 1)    # [N] -> bin idx
    weights = torch.zeros(nbins, dtype=torch.float64, device=xf.device)
    weights.scatter_add_(0, assign, torch.ones_like(xf, dtype=torch.float64))
    centroids = _lloyd_1d(grid, weights, levels, iters=iters)
    return centroids.to(torch.float32).to(x.device)


def nuq_quantize(x: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    """Nearest-signpost assignment onto ``centroids`` (KVQuant NUQ round-to-pole).

    Returns float codes in ``[0, len(centroids) - 1]`` via bucketize on the centroid
    midpoints; dequant is ``centroids[code]``. The arbitrary-codebook analogue of
    :func:`lloyd_max_quantize` (which uses the fixed Gaussian LUT).
    """
    bounds = 0.5 * (centroids[1:] + centroids[:-1])
    return torch.bucketize(x.to(torch.float32), bounds).to(torch.float32)


# ===========================================================================
# Variance normalization  (VarN / Sinkhorn) -- ported from sinkhorn.py
# ===========================================================================
def _imbalance(tile: torch.Tensor) -> torch.Tensor:
    """Sum of per-column-std spread and per-row-std spread (std-based).

    Works on the last two axes of ``tile`` (so it accepts [R,C] or [N,R,C]).
    Lower is better; a perfectly balanced tile gives ``imbalance == 2``.
    Returns a scalar for [R,C] input or [N] for [N,R,C].
    """
    sc = tile.std(dim=-2)  # reduce over rows  -> per-column std, shape [...,C]
    sr = tile.std(dim=-1)  # reduce over cols  -> per-row    std, shape [...,R]
    return (
        sc.amax(dim=-1) / sc.amin(dim=-1).clamp_min(1e-8)
        + sr.amax(dim=-1) / sr.amin(dim=-1).clamp_min(1e-8)
    )


def variance_normalize(
    M: torch.Tensor,
    iters: int = _DEFAULT_ITERATIONS,
    return_trace: bool = False,
):
    """Log-domain alternating std-balancing (VarN), ported byte-exact.

    Balances the last two axes so both row-std and column-std become uniform.
    Accepts a single tile ``[R, C]`` OR a batch ``[N, R, C]`` (balances the last
    two axes per-N). The invariant ``balanced == M / s_col / s_row`` holds.

    Faithful to ``methods/kvarn/reference/sinkhorn.py``:
      * log space, accumulating ``log(std)`` (sample std, ddof=1);
      * COLUMN pass first, then ROW pass, 16 iters by default;
      * ``cur`` recomputed from the ORIGINAL ``M`` each sub-step;
      * std clamp [1e-3, 1e3]; accumulated log-scale clip [-0.3, 10.0];
      * best-so-far snapshot (taken before the loop, updated on ``imb <= best``);
      * imbalance metric is std-based (see :func:`_imbalance`).

    Args:
        M:     [R, C] or [N, R, C] real tensor (cast to fp32 internally).
        iters: number of alternating col/row passes (default 16).
        return_trace: when True (batched [N,R,C] only), additionally return a
            per-iteration imbalance trace -- a list of ``iters + 1`` python
            floats. ``trace[0]`` is the mean (over tiles) imbalance of the raw
            tile; ``trace[i]`` (i>=1) is the mean running-MIN imbalance after the
            i-th col/row pass. This is a pure side-output: it does NOT change the
            default-path math, op order, or the (balanced, s_col, s_row) return.

    Returns:
        balanced: same shape as ``M``, fp32.
        s_col:    [1, C] (or [N, 1, C]) fp32 -- scale along axis -1.
        s_row:    [R, 1] (or [N, R, 1]) fp32 -- scale along axis -2.

        When ``return_trace=True`` the tuple is extended with a fourth element
        ``trace`` (list[float]); only supported for the batched [N,R,C] path.
    """
    if M.dim() == 2:
        if return_trace:
            raise ValueError("return_trace is only supported for batched [N,R,C] input")
        return _variance_normalize_2d(M, iters)
    if M.dim() == 3:
        return _variance_normalize_batched(M, iters, return_trace=return_trace)
    raise ValueError(f"variance_normalize expects 2D or 3D, got {M.dim()}D")


def _variance_normalize_2d(
    tile: torch.Tensor, iterations: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = tile.to(torch.float32)
    R, C = m.shape
    dev = m.device

    log_s_col = torch.zeros(1, C, device=dev)
    log_s_row = torch.zeros(R, 1, device=dev)

    cur = m / log_s_col.exp() / log_s_row.exp()
    imb_best = _imbalance(cur)
    sc_best = log_s_col.exp().clone()
    sr_best = log_s_row.exp().clone()

    for _ in range(iterations):
        col_std = cur.std(dim=0, keepdim=True).clamp(_CLIP_STD_MIN, _CLIP_STD_MAX)
        log_s_col = (log_s_col + col_std.log()).clip(_LOG_S_MIN, _LOG_S_MAX)
        cur = m / log_s_col.exp() / log_s_row.exp()

        row_std = cur.std(dim=1, keepdim=True).clamp(_CLIP_STD_MIN, _CLIP_STD_MAX)
        log_s_row = (log_s_row + row_std.log()).clip(_LOG_S_MIN, _LOG_S_MAX)
        cur = m / log_s_col.exp() / log_s_row.exp()

        imb = _imbalance(cur)
        if imb <= imb_best:
            imb_best = imb
            sc_best = log_s_col.exp().clone()
            sr_best = log_s_row.exp().clone()

    balanced = m / sc_best / sr_best
    return balanced, sc_best, sr_best


def _variance_normalize_batched(
    tiles: torch.Tensor, iterations: int, return_trace: bool = False
):
    m = tiles.to(torch.float32)
    N, R, C = m.shape
    dev = m.device

    log_s_col = torch.zeros(N, 1, C, device=dev)
    log_s_row = torch.zeros(N, R, 1, device=dev)

    cur = m / log_s_col.exp() / log_s_row.exp()
    imb_best = _imbalance(cur)  # [N]
    sc_best = log_s_col.exp().clone()
    sr_best = log_s_row.exp().clone()

    # Pure side-output: the per-iteration running-best imbalance trace. trace[0]
    # is the raw-tile imbalance (mean over tiles); every append below reads the
    # SAME ``imb_best`` the default best-so-far snapshot already maintains, so it
    # never reorders or alters the default-path math.
    trace: List[float] = [float(imb_best.mean().item())] if return_trace else []

    for _ in range(iterations):
        col_std = cur.std(dim=1, keepdim=True).clamp(_CLIP_STD_MIN, _CLIP_STD_MAX)
        log_s_col = (log_s_col + col_std.log()).clip(_LOG_S_MIN, _LOG_S_MAX)
        cur = m / log_s_col.exp() / log_s_row.exp()

        row_std = cur.std(dim=2, keepdim=True).clamp(_CLIP_STD_MIN, _CLIP_STD_MAX)
        log_s_row = (log_s_row + row_std.log()).clip(_LOG_S_MIN, _LOG_S_MAX)
        cur = m / log_s_col.exp() / log_s_row.exp()

        imb = _imbalance(cur)  # [N]
        better = imb <= imb_best
        if better.any():
            mask = better.view(N, 1, 1).to(log_s_col.dtype)
            sc_best = mask * log_s_col.exp() + (1 - mask) * sc_best
            sr_best = mask * log_s_row.exp() + (1 - mask) * sr_best
            imb_best = torch.where(better, imb, imb_best)
        # ``imb_best`` after this guarded block always equals
        # torch.minimum(imb_best_prev, imb): where imb<=best the masked update
        # writes imb, elsewhere it keeps best, and when no tile improves the
        # guard skips a no-op. So this records the same running-MIN trace as the
        # old exp4._varn_trace without touching the default snapshot logic above.
        if return_trace:
            trace.append(float(imb_best.mean().item()))

    balanced = m / sc_best / sr_best
    if return_trace:
        return balanced, sc_best, sr_best, trace
    return balanced, sc_best, sr_best


# ===========================================================================
# Metrics
# ===========================================================================
def mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Mean squared error over all elements; returns a 0-dim tensor (fp32)."""
    d = a.to(torch.float32) - b.to(torch.float32)
    return (d * d).mean()


def relative_l2(
    ref: torch.Tensor,
    approx: torch.Tensor,
    dim: Optional[Union[int, Sequence[int]]] = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Relative L2 error ``||approx - ref|| / ||ref||``.

    With ``dim=None`` returns a global scalar. Otherwise reduces over ``dim``
    (keepdim=False), giving e.g. per-token (dim=-1) or per-channel (dim=-2) error.
    """
    r = ref.to(torch.float32)
    a = approx.to(torch.float32)
    if dim is None:
        num = torch.linalg.vector_norm(a - r)
        den = torch.linalg.vector_norm(r).clamp_min(eps)
        return num / den
    dims = (dim,) if isinstance(dim, int) else tuple(dim)
    num = torch.sqrt(((a - r) ** 2).sum(dim=dims))
    den = torch.sqrt((r ** 2).sum(dim=dims)).clamp_min(eps)
    return num / den


def mag_dir_decompose(
    K: torch.Tensor,
    K_hat: torch.Tensor,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-token magnitude/direction error decomposition.

    For each token (row over the last/head_dim axis):
        E_M = (||k|| - ||k_hat||)^2                      (magnitude error)
        E_D = 2 * ||k|| * ||k_hat|| * (1 - cos theta)    (direction error)
        E_T = ||k - k_hat||^2                            (total)
    and algebraically ``E_M + E_D == E_T`` (verified to within fp tolerance).

    Args:
        K, K_hat: [..., D] tensors (reduction is over the last axis).

    Returns:
        (E_M, E_D, E_T) each of shape ``K.shape[:-1]`` (per-token), fp32.
    """
    k = K.to(torch.float32)
    kh = K_hat.to(torch.float32)
    nk = torch.linalg.vector_norm(k, dim=-1)
    nkh = torch.linalg.vector_norm(kh, dim=-1)
    dot = (k * kh).sum(dim=-1)
    cos = dot / (nk * nkh).clamp_min(eps)
    E_M = (nk - nkh) ** 2
    E_D = 2.0 * nk * nkh * (1.0 - cos)
    E_T = ((k - kh) ** 2).sum(dim=-1)
    return E_M, E_D, E_T


def cosine_drift(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Cosine drift ``1 - cos(a, b)`` along the last axis.

    Returns shape ``a.shape[:-1]`` (per-vector). 0 == identical direction.
    """
    af = a.to(torch.float32)
    bf = b.to(torch.float32)
    dot = (af * bf).sum(dim=-1)
    na = torch.linalg.vector_norm(af, dim=-1)
    nb = torch.linalg.vector_norm(bf, dim=-1)
    cos = dot / (na * nb).clamp_min(eps)
    return 1.0 - cos


def em_fraction_at_quantiles(
    E_M: torch.Tensor,
    E_T: torch.Tensor,
    quantiles: Sequence[float] = (0.001, 0.01, 0.05, 0.10, 0.50),
) -> dict:
    """Fraction of total error attributable to magnitude, at top error quantiles.

    Tokens are ranked by ``E_T`` (descending). For each ``q`` in ``quantiles`` the
    top-``q`` fraction of tokens is selected and the aggregate
    ``sum(E_M) / sum(E_T)`` over that set is reported.

    Args:
        E_M, E_T: per-token tensors of identical shape (any leading dims;
                  flattened internally).
        quantiles: top fractions, e.g. {0.1%, 1%, 5%, 10%, 50%}.

    Returns:
        dict mapping each quantile (float) -> E_M/E_T fraction (python float).
    """
    em = E_M.reshape(-1).to(torch.float32)
    et = E_T.reshape(-1).to(torch.float32)
    n = et.numel()
    order = torch.argsort(et, descending=True)
    em_s = em[order]
    et_s = et[order]
    out = {}
    for q in quantiles:
        k = max(1, int(math.ceil(q * n)))
        num = em_s[:k].sum()
        den = et_s[:k].sum().clamp_min(1e-30)
        out[float(q)] = float((num / den).item())
    return out


def attention(
    q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    causal: bool = False,
) -> torch.Tensor:
    """Scaled dot-product attention output ``softmax(qK^T/sqrt(d)) V``.

    Supports both a multi-query input ``q`` of shape ``[..., Tq, D]`` and a
    single-step query ``[..., D]`` (returns ``[..., D]``). ``K``/``V`` are
    ``[..., Tk, D]``. Leading dims must broadcast across q/K/V.

    Args:
        q:      [..., Tq, D] or [..., D].
        K, V:   [..., Tk, D].
        causal: if True (only meaningful for the multi-query form) apply a causal
                mask aligning the LAST Tq keys with the queries (key index j is
                visible to query i iff ``j <= i + (Tk - Tq)``).

    Returns:
        [..., Tq, D] (multi-query) or [..., D] (single-step), dtype of ``q``.
    """
    single_step = q.dim() == K.dim() - 1
    qf = q.to(torch.float32)
    Kf = K.to(torch.float32)
    Vf = V.to(torch.float32)
    D = Kf.shape[-1]
    scale = 1.0 / math.sqrt(D)

    if single_step:
        qf = qf.unsqueeze(-2)  # [..., 1, D]

    scores = torch.matmul(qf, Kf.transpose(-1, -2)) * scale  # [..., Tq, Tk]

    if causal and not single_step:
        Tq = qf.shape[-2]
        Tk = Kf.shape[-2]
        offset = Tk - Tq
        i = torch.arange(Tq, device=scores.device).unsqueeze(-1)  # [Tq,1]
        j = torch.arange(Tk, device=scores.device).unsqueeze(0)   # [1,Tk]
        allowed = j <= (i + offset)
        scores = scores.masked_fill(~allowed, float("-inf"))

    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, Vf)  # [..., Tq, D]

    if single_step:
        out = out.squeeze(-2)  # [..., D]
    return out.to(q.dtype)


# ===========================================================================
# Output-impact-aware metrics (attention distribution / inner-product)
#   attention_kl              KL between ref vs quantized attention weights
#   bias_variance_decompose   mse == bias^2 + variance split of a signed error
#   attention_weighted_mean   importance-weighted mean (weights = attention mass)
#
# All three are calibration-free, single-attention-layer (no full-model
# inference) and method-agnostic: they read only the existing Quantizer
# round-trip + the attention harness, so a method that does not "do" the thing
# simply lands at the trivial value (itself honest signal).
# ===========================================================================
def attention_kl(
    logits_ref: torch.Tensor,
    logits_q: torch.Tensor,
    dim: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward / reverse KL between two attention distributions.

    Softmaxes ``logits_ref`` and ``logits_q`` along ``dim`` into distributions
    ``p`` (reference, fp16) and ``q`` (quantized), then returns::

        kl_fwd = KL(p || q) = sum_j p_j (log p_j - log q_j)
        kl_rev = KL(q || p) = sum_j q_j (log q_j - log p_j)

    each reduced over ``dim`` (output shape == the broadcast leading dims). Both
    are ``>= 0`` and ``0`` iff ``p == q``; in general ``kl_fwd != kl_rev``.

    The caller passes logits already on the genuine attention temperature
    (``q . K^T / sqrt(d)``) so ``p``/``q`` are the real attention weights. This is
    the output-distribution divergence (KVarN's Fig.3) that average MAE/MSE
    flatten -- it up-weights exactly the tail tokens where a heavy quantization
    error reshapes which token attention lands on. Computed via ``log_softmax``
    for numerical stability (no epsilon floor needed); a final ``clamp_min(0)``
    only erases sub-ULP fp negativity.
    """
    lp = torch.log_softmax(logits_ref.to(torch.float32), dim=dim)
    lq = torch.log_softmax(logits_q.to(torch.float32), dim=dim)
    p = lp.exp()
    q = lq.exp()
    kl_fwd = (p * (lp - lq)).sum(dim=dim).clamp_min(0.0)
    kl_rev = (q * (lq - lp)).sum(dim=dim).clamp_min(0.0)
    return kl_fwd, kl_rev


def bias_variance_decompose(
    err: torch.Tensor,
    dim: Optional[Union[int, Sequence[int]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose a signed error into ``(bias, variance, mse)`` with ``mse == bias^2 + variance``.

    ``bias`` is the mean signed error, ``variance`` the POPULATION variance (mean
    squared deviation from that mean), ``mse`` the mean squared error;
    algebraically ``mse == bias**2 + variance`` (exact up to fp). With
    ``dim=None`` every output is a scalar (reduce over all elements); otherwise
    reduce over ``dim`` (keepdim=False).

    Applied to the attention-logit error ``q.k_hat - q.k`` this separates an
    UNBIASED-but-noisy estimator (``bias ~ 0``, all error is variance -- QJL /
    randomized inner products, TurboQuant's unbiased dot product) from a
    BIASED-but-tight one (a systematic signed shift -- asymmetric RTN,
    scale-absorption), which a plain MSE cannot tell apart (they can share an MSE).
    """
    e = err.to(torch.float32)
    if dim is None:
        bias = e.mean()
        mse = (e * e).mean()
    else:
        dims = (dim,) if isinstance(dim, int) else tuple(dim)
        bias = e.mean(dim=dims)
        mse = (e * e).mean(dim=dims)
    var = (mse - bias * bias).clamp_min(0.0)
    return bias, var, mse


def attention_weighted_mean(
    values: torch.Tensor,
    weights: torch.Tensor,
    dim: int = -1,
    eps: float = 1e-20,
) -> torch.Tensor:
    """Weighted mean ``sum(weights * values) / sum(weights)`` along ``dim``.

    With ``weights`` an attention distribution (non-negative, sums to 1 over
    ``dim``) this is the importance-weighted average: weighting each token's
    reconstruction error by the attention mass it actually receives rewards
    methods that protect high-attention tokens (the calibration-free,
    gradient-free stand-in for Fisher sensitivity). Reduces to the plain mean
    when weights are uniform, and to a single element when one-hot.
    """
    v = values.to(torch.float32)
    w = weights.to(torch.float32)
    num = (w * v).sum(dim=dim)
    den = w.sum(dim=dim).clamp_min(eps)
    return num / den


# ===========================================================================
# Bit-budget accounting
# ===========================================================================
def aux_bits(
    n_aux_params: int,
    group_size: int,
    aux_bits_each: float = 8.0,
) -> float:
    """Bits-per-element contributed by ``n_aux_params`` aux values per G-group.

    Each group of ``group_size`` quantized elements carries ``n_aux_params``
    auxiliary parameters (scales / zero-points). At ``aux_bits_each`` bits apiece
    the per-element overhead is ``n_aux_params * aux_bits_each / group_size``.

    Example (paper accounting, G=128): one FP8 scale + one FP16 zero per group ->
    ``aux_bits(1, 128, 8) + aux_bits(1, 128, 16) = 0.0625 + 0.125 = 0.1875``,
    which on top of 2-bit codes lands near the reported ~2.3 bits/element budget.
    """
    return n_aux_params * aux_bits_each / float(group_size)


def rtn_aux_bits(group_size: int, n_scales: int = 1) -> float:
    """RTN aux bits/element: ``n_scales`` FP8 scales + one FP16 zero per group.

    Centralizes the per-group RTN auxiliary overhead shared by every uniform-RTN
    method. Each group of ``group_size`` quantized elements carries ``n_scales``
    FP8 scale values plus a single FP16 zero-point::

        rtn_aux_bits(g, n) == n * aux_bits(1, g, 8.0) + aux_bits(1, g, 16.0)

    The 1-scale form (rtn/quarot/kvquant/kivi) is ``n_scales=1``; KVarN folds two
    scales (RTN scale + sinkhorn scale) so it uses ``n_scales=2``. At ``g=128``
    the 1-scale aux is ``0.0625 + 0.125 = 0.1875`` and the 2-scale aux is
    ``2*0.0625 + 0.125 = 0.25``, matching the per-method inline accounting exactly.
    """
    return n_scales * aux_bits(1, group_size, 8.0) + aux_bits(1, group_size, 16.0)


def group_for_reduce_dim(reduce_dim: int, D: int, T: int) -> int:
    """Effective per-scale group size for a reduction axis on a ``[..., T, D]`` tile.

    A per-token reduction (``reduce_dim == -1``, reduce over head_dim) means one
    scale/zero pair covers ``D`` elements; any other axis (per-channel,
    ``reduce_dim == -2``, reduce over seq_len) means one pair covers ``T``
    elements. Mirrors the inline ``D if reduce_dim == -1 else T`` used by the
    rotation/outlier RTN methods.
    """
    return D if reduce_dim == -1 else T
