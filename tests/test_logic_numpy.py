"""Torch-free NumPy validation of KVarN core math.

This module re-implements the *numerical contracts* of the suite's hot paths in
pure NumPy so they can be exercised on a machine without torch/CUDA (e.g. local
Python 3.14). It deliberately mirrors the exact conventions of:

  * ``kvqbench/common.py``         (Hadamard, pack/unpack, VarN/sinkhorn)
  * ``kvqbench/methods/kvarn.py``  (asymmetric per-row RTN, scale absorption)
  * ``kvqbench/methods/kvarn/reference/sinkhorn.py`` (byte-exact VarN algorithm)

Each test asserts an algebraic invariant the GPU code relies on. The real
torch/CUDA smoke test runs later on the RunPod 4090; this is the cheap pre-flight.

Covered:
  (a) Sylvester Hadamard is orthonormal AND symmetric (H == H.T, H @ H == I).
  (b) Asymmetric per-row RTN round-trip max-error <= scale/2 within a group.
  (c) pack/unpack is lossless for bits in {2, 4, 8}.
  (d) VarN alternating std-balancing reduces the imbalance metric vs the
      unbalanced tile AND is invertible (M ~= balanced * s_row * s_col).

Run directly (``python3 tests/test_logic_numpy.py``) for a human summary, or via
``pytest`` (each ``test_*`` function is an independent assertion).
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# Constants ported verbatim from methods/kvarn/reference/sinkhorn.py & common.py
# ---------------------------------------------------------------------------
_DEFAULT_ITERATIONS = 16
_CLIP_STD_MIN = 1e-3
_CLIP_STD_MAX = 1e3
_LOG_S_MIN = -0.3
_LOG_S_MAX = 10.0


# ===========================================================================
# (a) Hadamard -- numpy port of common.hadamard_matrix
# ===========================================================================
def hadamard_matrix(n: int) -> np.ndarray:
    """Normalized Sylvester (Walsh-Hadamard) matrix of order n (power of two).

    Mirrors ``common.hadamard_matrix``: recursive build in float64 from the 2x2
    kernel, then normalize by 1/sqrt(n) so entries are +/- 1/sqrt(n). Symmetric,
    orthonormal, hence its own inverse.
    """
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"hadamard_matrix requires n a power of two, got {n}")
    H = np.ones((1, 1), dtype=np.float64)
    while H.shape[0] < n:
        top = np.concatenate([H, H], axis=1)
        bot = np.concatenate([H, -H], axis=1)
        H = np.concatenate([top, bot], axis=0)
    return H / math.sqrt(n)


# ===========================================================================
# (b) Asymmetric per-row RTN -- numpy port of kvarn._rtn_per_row
#     (zp = row-min, scale = (max-min)/qmax clamp_min 1e-10), per-row group.
# ===========================================================================
def rtn_per_row(M: np.ndarray, bits: int):
    """Asymmetric per-row RTN over the last axis (whole row = one group).

    Returns (code, scale, zp). Matches ``kvarn._rtn_per_row`` /
    reference ``_asymmetric_rtn_per_row``.
    """
    qmax = (1 << bits) - 1
    lo = M.min(axis=-1, keepdims=True)
    hi = M.max(axis=-1, keepdims=True)
    scale = np.maximum((hi - lo) / qmax, 1e-10)
    zp = lo
    code = np.clip(np.round((M - zp) / scale), 0, qmax)
    return code, scale, zp


def rtn_dequant_per_row(code: np.ndarray, scale: np.ndarray, zp: np.ndarray) -> np.ndarray:
    """Inverse of :func:`rtn_per_row`: ``code * scale + zp`` (KVarN convention)."""
    return code * scale + zp


# ===========================================================================
# (c) Low-bit pack/unpack -- numpy port of common.{pack,unpack}_lowbit
#     PACK = 8 // bits values per uint8, little-endian within the byte.
# ===========================================================================
def pack_lowbit(q: np.ndarray, bits: int) -> np.ndarray:
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"pack_lowbit supports bits in {{2,3,4,8}}, got {bits}")
    pack = 8 // bits
    C = q.shape[-1]
    if C % pack != 0:
        raise ValueError(f"last dim {C} must be divisible by {pack} for {bits}-bit")
    mask = (1 << bits) - 1
    qq = (q.astype(np.uint8) & mask).reshape(*q.shape[:-1], C // pack, pack)
    out = qq[..., 0].copy()
    for j in range(1, pack):
        out = out | (qq[..., j] << (j * bits)).astype(np.uint8)
    return out.astype(np.uint8)


def unpack_lowbit(p: np.ndarray, bits: int, numel: int) -> np.ndarray:
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"unpack_lowbit supports bits in {{2,3,4,8}}, got {bits}")
    pack = 8 // bits
    if numel % pack != 0:
        raise ValueError(f"numel {numel} must be divisible by {pack} for {bits}-bit")
    mask = (1 << bits) - 1
    p = p.astype(np.uint8)
    vals = np.stack(
        [((p >> (j * bits)) & mask) for j in range(pack)], axis=-1
    )  # [..., numel//pack, pack]
    out = vals.reshape(*p.shape[:-1], numel)
    return out.astype(np.uint8)


# ===========================================================================
# (d) VarN / sinkhorn -- numpy port of common._variance_normalize_2d
#     log space, COLUMN pass then ROW pass, std clamp + log-scale clip,
#     best-so-far selection, std-based imbalance.
# ===========================================================================
def _std(x: np.ndarray, axis: int, keepdims: bool) -> np.ndarray:
    """Sample std (ddof=1) -- matches torch.std default (unbiased)."""
    return x.std(axis=axis, keepdims=keepdims, ddof=1)


def imbalance(tile: np.ndarray) -> np.ndarray:
    """Std-based imbalance: column-std spread + row-std spread. Lower is better;
    a perfectly balanced tile gives 2.0. Mirrors ``common._imbalance``."""
    sc = _std(tile, axis=-2, keepdims=False)  # per-column std, [..., C]
    sr = _std(tile, axis=-1, keepdims=False)  # per-row std,    [..., R]
    return (
        sc.max(axis=-1) / np.maximum(sc.min(axis=-1), 1e-8)
        + sr.max(axis=-1) / np.maximum(sr.min(axis=-1), 1e-8)
    )


def variance_normalize_2d(tile: np.ndarray, iterations: int = _DEFAULT_ITERATIONS):
    """2D log-domain alternating std-balancing. Returns (balanced, s_col, s_row)
    with invariant ``balanced == tile / s_col / s_row``. Byte-faithful port of
    ``common._variance_normalize_2d``."""
    m = tile.astype(np.float64)
    R, C = m.shape

    log_s_col = np.zeros((1, C), dtype=np.float64)
    log_s_row = np.zeros((R, 1), dtype=np.float64)

    cur = m / np.exp(log_s_col) / np.exp(log_s_row)
    imb_best = imbalance(cur)
    sc_best = np.exp(log_s_col).copy()
    sr_best = np.exp(log_s_row).copy()

    for _ in range(iterations):
        col_std = np.clip(_std(cur, axis=0, keepdims=True), _CLIP_STD_MIN, _CLIP_STD_MAX)
        log_s_col = np.clip(log_s_col + np.log(col_std), _LOG_S_MIN, _LOG_S_MAX)
        cur = m / np.exp(log_s_col) / np.exp(log_s_row)

        row_std = np.clip(_std(cur, axis=1, keepdims=True), _CLIP_STD_MIN, _CLIP_STD_MAX)
        log_s_row = np.clip(log_s_row + np.log(row_std), _LOG_S_MIN, _LOG_S_MAX)
        cur = m / np.exp(log_s_col) / np.exp(log_s_row)

        imb = imbalance(cur)
        if imb <= imb_best:
            imb_best = imb
            sc_best = np.exp(log_s_col).copy()
            sr_best = np.exp(log_s_row).copy()

    balanced = m / sc_best / sr_best
    return balanced, sc_best, sr_best


# ===========================================================================
# Tests
# ===========================================================================
def test_hadamard_orthonormal_symmetric():
    """(a) H == H.T and H @ H == I for several powers of two."""
    for n in (2, 4, 8, 16, 128):
        H = hadamard_matrix(n)
        # entries are +/- 1/sqrt(n)
        assert np.allclose(np.abs(H), 1.0 / math.sqrt(n)), f"n={n} entry magnitude"
        # symmetric
        assert np.allclose(H, H.T, atol=1e-12), f"n={n} not symmetric"
        # orthonormal -> own inverse
        I = np.eye(n)
        assert np.allclose(H @ H, I, atol=1e-10), f"n={n} H@H != I"
        assert np.allclose(H @ H.T, I, atol=1e-10), f"n={n} H@H.T != I"
        # round-trip on data: (x @ H) @ H == x
        rng = np.random.default_rng(0)
        x = rng.standard_normal((5, n))
        assert np.allclose((x @ H) @ H, x, atol=1e-10), f"n={n} rotate round-trip"


def test_rtn_round_trip_maxerr_within_half_scale():
    """(b) Asymmetric per-row RTN dequant error <= scale/2 within each group."""
    rng = np.random.default_rng(1)
    for bits in (2, 3, 4, 8):
        # rows are independent groups; mix scales so each row has its own range
        R, C = 32, 128
        M = rng.standard_normal((R, C)) * rng.uniform(0.1, 5.0, size=(R, 1))
        M = M + rng.uniform(-3.0, 3.0, size=(R, 1))  # per-row offset
        code, scale, zp = rtn_per_row(M, bits)
        M_hat = rtn_dequant_per_row(code, scale, zp)
        err = np.abs(M - M_hat)
        # Every reconstructed value lies within half a quantization step of the
        # original (round-to-nearest guarantee), per-row scale broadcast.
        half_scale = (scale / 2.0)  # [R,1] broadcasts over C
        # tiny fp slack
        assert np.all(err <= half_scale + 1e-6), (
            f"bits={bits} max err {err.max():.6g} exceeds half-scale "
            f"{float(half_scale.max()):.6g}"
        )
        # codes are within representable range
        qmax = (1 << bits) - 1
        assert code.min() >= 0 and code.max() <= qmax, f"bits={bits} code range"


def test_pack_unpack_lossless():
    """(c) pack -> unpack is the identity for bits in {2,4,8}."""
    rng = np.random.default_rng(2)
    for bits in (2, 4, 8):
        qmax = (1 << bits) - 1
        pack = 8 // bits
        # last dim divisible by pack
        shape = (3, 7, 16 * pack)
        q = rng.integers(0, qmax + 1, size=shape, dtype=np.uint8)
        packed = pack_lowbit(q, bits)
        assert packed.shape[-1] == shape[-1] // pack, f"bits={bits} packed shape"
        unpacked = unpack_lowbit(packed, bits, shape[-1])
        assert unpacked.shape == q.shape, f"bits={bits} unpacked shape"
        assert np.array_equal(unpacked, q), f"bits={bits} pack/unpack not lossless"


def test_varn_reduces_imbalance_and_invertible():
    """(d) VarN reduces the imbalance metric vs a deliberately unbalanced tile
    AND the (balanced, s_col, s_row) factoring reconstructs the input."""
    rng = np.random.default_rng(3)
    R, C = 64, 128  # head_dim x group, matching KVarN K-tile orientation

    # Build a deliberately UNBALANCED tile: rows and columns get wildly
    # different scales so per-row-std and per-col-std spreads are large.
    base = rng.standard_normal((R, C))
    row_scales = np.exp(rng.uniform(-1.5, 1.5, size=(R, 1)))
    col_scales = np.exp(rng.uniform(-1.5, 1.5, size=(1, C)))
    M = base * row_scales * col_scales

    imb_before = float(imbalance(M))
    balanced, s_col, s_row = variance_normalize_2d(M, iterations=16)
    imb_after = float(imbalance(balanced))

    # Reduction: balancing must lower (or at worst equal) the imbalance metric.
    assert imb_after <= imb_before + 1e-9, (
        f"VarN did not reduce imbalance: before={imb_before:.4f} "
        f"after={imb_after:.4f}"
    )
    # For a clearly unbalanced tile we expect a STRICT, meaningful reduction.
    assert imb_after < imb_before, (
        f"VarN expected strict reduction: before={imb_before:.4f} "
        f"after={imb_after:.4f}"
    )

    # Invertibility: M reconstructs from balanced * s_row * s_col.
    M_rec = balanced * s_row * s_col
    assert np.allclose(M_rec, M, atol=1e-8, rtol=1e-6), (
        "VarN factoring not invertible: max abs diff "
        f"{np.abs(M_rec - M).max():.3e}"
    )

    # Shapes match the contract (s_col [1,C], s_row [R,1]).
    assert s_col.shape == (1, C), f"s_col shape {s_col.shape}"
    assert s_row.shape == (R, 1), f"s_row shape {s_row.shape}"

    return imb_before, imb_after


# ===========================================================================
# (e) 1-D Lloyd / NUQ codebooks -- numpy port of common._lloyd_1d /
#     lloyd_max_codebook / nuq_codebook / nuq_quantize.
#     np.searchsorted(b, x, side="left") == torch.bucketize(x, b, right=False).
# ===========================================================================
def lloyd_1d(grid, weights, levels, iters=100, atol=1e-8):
    """Deterministic weighted 1-D Lloyd over a fixed grid. Port of common._lloyd_1d."""
    grid = grid.astype(np.float64)
    weights = weights.astype(np.float64)
    cdf = np.cumsum(weights)
    cdf = cdf / max(cdf[-1], 1e-12)
    qs = (np.arange(levels, dtype=np.float64) + 0.5) / levels
    idx = np.clip(np.searchsorted(cdf, np.clip(qs, 0.0, 1.0)), 0, grid.size - 1)
    centroids = grid[idx].copy()
    for _ in range(iters):
        bounds = 0.5 * (centroids[1:] + centroids[:-1])
        assign = np.searchsorted(bounds, grid, side="left")
        sums = np.zeros(levels)
        np.add.at(sums, assign, grid * weights)
        cnts = np.zeros(levels)
        np.add.at(cnts, assign, weights)
        new = np.where(cnts > 0, sums / np.maximum(cnts, 1e-12), centroids)
        if np.allclose(new, centroids, atol=atol):
            centroids = new
            break
        centroids = new
    return np.sort(centroids)


def lloyd_max_codebook(bits):
    """N(0,1)-optimal Lloyd-Max centroids. Port of common.lloyd_max_codebook."""
    grid = np.linspace(-6.0, 6.0, 8192).astype(np.float64)
    w = np.exp(-0.5 * grid * grid)
    return lloyd_1d(grid, w, 1 << bits, iters=100).astype(np.float32)


def nuq_codebook(x, bits, nbins=2048, iters=50):
    """Data-driven non-uniform codebook. Port of common.nuq_codebook."""
    levels = 1 << bits
    xf = np.clip(x.astype(np.float32).reshape(-1), -1.0, 1.0)
    edges = np.linspace(-1.0, 1.0, nbins + 1).astype(np.float32)
    grid = 0.5 * (edges[1:] + edges[:-1])
    if xf.size == 0:
        sel = np.round(np.linspace(0, nbins - 1, levels)).astype(int)
        return grid[sel].astype(np.float32)
    assign = np.clip(np.searchsorted(edges[1:-1], xf, side="left"), 0, nbins - 1)
    weights = np.zeros(nbins, dtype=np.float64)
    np.add.at(weights, assign, 1.0)
    return lloyd_1d(grid.astype(np.float64), weights, levels, iters=iters).astype(np.float32)


def nuq_quantize(x, centroids):
    """Nearest-signpost assignment. Port of common.nuq_quantize."""
    bounds = 0.5 * (centroids[1:] + centroids[:-1])
    return np.searchsorted(bounds, x.astype(np.float32), side="left")


def uniform_quantize_unit(x, bits):
    """Asymmetric uniform RTN over the fixed [-1,1] range -- the NUQ baseline."""
    qmax = (1 << bits) - 1
    scale = 2.0 / qmax
    code = np.clip(np.round((x + 1.0) / scale), 0, qmax)
    return -1.0 + code * scale


def test_lloyd_max_known_centroids():
    """(e1) Lloyd-Max N(0,1) 2-bit centroids match the textbook +/-0.4528,+/-1.510.

    Pins ``common.lloyd_max_codebook`` so the ``_lloyd_1d`` refactor cannot have
    perturbed TurboQuant's validated centroids.
    """
    cb = lloyd_max_codebook(2)
    expected = np.array([-1.5104, -0.4528, 0.4528, 1.5104])
    assert cb.shape == (4,), f"codebook shape {cb.shape}"
    assert np.allclose(cb, expected, atol=5e-3), f"2-bit Lloyd-Max centroids {cb} != {expected}"
    assert np.allclose(cb, -cb[::-1], atol=1e-3), "Lloyd-Max codebook not symmetric"
    assert np.all(np.diff(cb) > 0), "codebook not strictly increasing"


def test_nuq_roundtrip_monotonic_and_beats_uniform():
    """(e2) NUQ codebook: deterministic, reconstruction MSE monotonically decreasing
    in bits, and on a peaked distribution it beats a uniform [-1,1] quantizer at 2-bit."""
    rng = np.random.default_rng(7)
    x = np.concatenate(
        [0.06 * rng.standard_normal(20000), 0.9 * rng.standard_normal(1000)]
    )
    x = np.clip(x / np.quantile(np.abs(x), 0.999), -1.0, 1.0)

    cb_a = nuq_codebook(x, 2)
    cb_b = nuq_codebook(x, 2)
    assert np.array_equal(cb_a, cb_b), "NUQ codebook not deterministic"
    assert cb_a.shape == (4,) and np.all(np.diff(cb_a) >= 0), "NUQ codebook shape/order"

    prev = None
    for bits in (2, 3, 4):
        cb = nuq_codebook(x, bits)
        xhat = cb[nuq_quantize(x, cb)]
        mse = float(np.mean((x - xhat) ** 2))
        if prev is not None:
            assert mse <= prev + 1e-9, f"NUQ MSE not monotonic at {bits}-bit: {mse} > {prev}"
        prev = mse

    cb2 = nuq_codebook(x, 2)
    nuq_mse = float(np.mean((x - cb2[nuq_quantize(x, cb2)]) ** 2))
    uni_mse = float(np.mean((x - uniform_quantize_unit(x, 2)) ** 2))
    assert nuq_mse < uni_mse, f"NUQ ({nuq_mse:.5f}) did not beat uniform ({uni_mse:.5f})"
    return nuq_mse, uni_mse


# ===========================================================================
# (f) Output-impact metrics -- numpy ports of common.attention_kl /
#     bias_variance_decompose / attention_weighted_mean (the roadmap's primary
#     calibration-free, single-attention-layer additions).
# ===========================================================================
def _log_softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    z = x - m
    return z - np.log(np.sum(np.exp(z), axis=axis, keepdims=True))


def attention_kl(logits_ref, logits_q, axis=-1):
    """Forward/reverse KL of softmax(logits_ref) vs softmax(logits_q).
    Port of ``common.attention_kl``."""
    lp = _log_softmax(logits_ref.astype(np.float64), axis)
    lq = _log_softmax(logits_q.astype(np.float64), axis)
    p, q = np.exp(lp), np.exp(lq)
    kl_fwd = np.clip(np.sum(p * (lp - lq), axis=axis), 0.0, None)
    kl_rev = np.clip(np.sum(q * (lq - lp), axis=axis), 0.0, None)
    return kl_fwd, kl_rev


def bias_variance_decompose(err, axis=None):
    """(bias, variance, mse) with mse == bias^2 + variance. Port of
    ``common.bias_variance_decompose``."""
    e = err.astype(np.float64)
    bias = e.mean(axis=axis)
    mse = (e * e).mean(axis=axis)
    var = np.clip(mse - bias * bias, 0.0, None)
    return bias, var, mse


def attention_weighted_mean(values, weights, axis=-1, eps=1e-20):
    """sum(w*v)/sum(w) along axis. Port of ``common.attention_weighted_mean``."""
    v, w = values.astype(np.float64), weights.astype(np.float64)
    num = np.sum(w * v, axis=axis)
    den = np.clip(np.sum(w, axis=axis), eps, None)
    return num / den


def test_attention_kl_nonneg_zero_and_asymmetric():
    """(f1) KL >= 0, == 0 iff identical, generally asymmetric, matches the def."""
    rng = np.random.default_rng(11)
    lr = rng.standard_normal((4, 50))
    lq = lr + 0.3 * rng.standard_normal((4, 50))
    kf, kr = attention_kl(lr, lq, axis=-1)
    assert np.all(kf >= -1e-12) and np.all(kr >= -1e-12), "KL must be >= 0"
    # identical logits -> both KLs are exactly ~0
    kf0, kr0 = attention_kl(lr, lr.copy(), axis=-1)
    assert np.allclose(kf0, 0.0, atol=1e-10) and np.allclose(kr0, 0.0, atol=1e-10)
    # a generic perturbation gives forward != reverse KL
    assert not np.allclose(kf, kr, atol=1e-6), "fwd and rev KL unexpectedly equal"
    # matches the direct sum p (log p - log q)
    p = np.exp(_log_softmax(lr, -1))
    q = np.exp(_log_softmax(lq, -1))
    direct = np.sum(p * (np.log(p) - np.log(q)), axis=-1)
    assert np.allclose(kf, np.clip(direct, 0.0, None), atol=1e-9), "KL != definition"


def test_bias_variance_decompose_identity():
    """(f2) mse == bias^2 + variance, and the two limiting cases."""
    rng = np.random.default_rng(12)
    err = 0.7 + 0.5 * rng.standard_normal((6, 200))  # biased AND noisy
    bias, var, mse = bias_variance_decompose(err, axis=None)
    assert abs(mse - (bias ** 2 + var)) < 1e-9, "mse != bias^2 + variance"
    # constant error: zero variance, all MSE is bias^2 (biased-but-tight limit)
    b2, v2, m2 = bias_variance_decompose(np.full((10,), -0.4), axis=None)
    assert abs(v2) < 1e-12 and abs(m2 - b2 ** 2) < 1e-12, "constant-error case"
    # zero-mean symmetric error: ~0 bias, all MSE is variance (unbiased-but-noisy)
    b3, v3, m3 = bias_variance_decompose(np.array([1.0, -1.0, 2.0, -2.0]), axis=None)
    assert abs(b3) < 1e-12 and abs(v3 - m3) < 1e-12, "zero-mean case"
    return float(bias), float(var)


def test_attention_weighted_mean_uniform_and_onehot():
    """(f3) weighted mean == plain mean (uniform w), selected element (one-hot w)."""
    rng = np.random.default_rng(13)
    vals = rng.standard_normal((3, 8))
    uni = np.ones((3, 8)) / 8.0
    assert np.allclose(attention_weighted_mean(vals, uni, -1), vals.mean(axis=-1),
                       atol=1e-12), "uniform weights != plain mean"
    onehot = np.zeros((3, 8))
    onehot[:, 2] = 1.0
    assert np.allclose(attention_weighted_mean(vals, onehot, -1), vals[:, 2],
                       atol=1e-12), "one-hot weights != selected element"
    w = np.abs(rng.standard_normal((3, 8))) + 0.1
    manual = np.sum(w * vals, axis=-1) / np.sum(w, axis=-1)
    assert np.allclose(attention_weighted_mean(vals, w, -1), manual, atol=1e-12), \
        "weighted mean != manual"


def _run_all():
    results = []
    tests = [
        ("hadamard orthonormal+symmetric", test_hadamard_orthonormal_symmetric),
        ("RTN round-trip <= scale/2", test_rtn_round_trip_maxerr_within_half_scale),
        ("pack/unpack lossless {2,4,8}", test_pack_unpack_lossless),
        ("VarN reduces imbalance + invertible", test_varn_reduces_imbalance_and_invertible),
        ("Lloyd-Max 2-bit centroids pinned", test_lloyd_max_known_centroids),
        ("NUQ monotonic + beats uniform", test_nuq_roundtrip_monotonic_and_beats_uniform),
        ("attention-KL >=0/zero/asymmetric", test_attention_kl_nonneg_zero_and_asymmetric),
        ("bias^2+variance == mse", test_bias_variance_decompose_identity),
        ("attention-weighted mean limits", test_attention_weighted_mean_uniform_and_onehot),
    ]
    extra = {}
    for label, fn in tests:
        try:
            out = fn()
            if label.startswith("VarN") and isinstance(out, tuple):
                extra["varn"] = out
            if label.startswith("NUQ") and isinstance(out, tuple):
                extra["nuq"] = out
            results.append((label, True, None))
        except AssertionError as exc:
            results.append((label, False, str(exc)))
        except Exception as exc:  # noqa: BLE001
            results.append((label, False, f"{type(exc).__name__}: {exc}"))
    return results, extra


if __name__ == "__main__":
    import sys

    results, extra = _run_all()
    print("=" * 64)
    print("KVarN torch-free NumPy logic validation")
    print("=" * 64)
    n_pass = 0
    for label, ok, msg in results:
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {label}")
        if not ok:
            print(f"         -> {msg}")
        n_pass += int(ok)
    if "varn" in extra:
        before, after = extra["varn"]
        print(f"  (VarN imbalance: {before:.4f} -> {after:.4f})")
    if "nuq" in extra:
        nuq_mse, uni_mse = extra["nuq"]
        print(f"  (NUQ 2-bit MSE: {nuq_mse:.5f} vs uniform {uni_mse:.5f})")
    print("-" * 64)
    print(f"  {n_pass}/{len(results)} checks passed")
    print("=" * 64)
    sys.exit(0 if n_pass == len(results) else 1)
