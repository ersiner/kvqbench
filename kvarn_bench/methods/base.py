"""kvarn_bench.methods.base — Quantizer ABC and three-region helper.

Every quantizer subclasses :class:`Quantizer` and implements ``quantize`` /
``dequantize`` over K, V tensors of shape ``[B, Hkv, T, D]``. The three-region
(sink fp16 + quantized body + residual fp16) split is provided here so each
method only quantizes the dense body and keeps sink/residual slices verbatim.
"""

from __future__ import annotations

import abc
from typing import Any, Dict, Tuple

import torch


def is_passthrough_bits(bits: int) -> bool:
    """True when ``bits`` should bypass low-bit quantization (fp16 verbatim).

    Low-bit packing only handles {2,3,4,8}; ``bits >= 16`` is the SPEC's identity
    sanity check, where the body is stored fp16 so the round-trip MSE is exactly 0.
    """
    return bits >= 16


def state_tensor_bytes(obj: Any) -> int:
    """Sum ``element_size * nelement`` over every torch.Tensor in a nested state.

    Recurses through dicts / lists / tuples. Non-tensor leaves contribute 0.
    Use this to measure ACTUAL stored bytes of a packed state.
    """
    total = 0
    if isinstance(obj, torch.Tensor):
        return obj.element_size() * obj.nelement()
    if isinstance(obj, dict):
        for v in obj.values():
            total += state_tensor_bytes(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            total += state_tensor_bytes(v)
    return total


def split_regions(
    X: torch.Tensor, sink: int, residual: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
    """Split ``[B, Hkv, T, D]`` along T into (sink, body, residual) slices.

    The first ``sink`` tokens and the last ``residual`` tokens are kept fp16 and
    excluded from quantization; the middle is the quantizable body.

    Returns:
        (sink_slice, body_slice, residual_slice, n_sink, n_body, n_residual).
        Any region may be an empty tensor (with T-dim length 0). Clamps so that
        sink + residual never exceeds T.
    """
    T = X.shape[-2]
    n_sink = max(0, min(sink, T))
    n_residual = max(0, min(residual, T - n_sink))
    n_body = T - n_sink - n_residual
    sink_slice = X[..., :n_sink, :]
    body_slice = X[..., n_sink : n_sink + n_body, :]
    residual_slice = X[..., n_sink + n_body :, :]
    return sink_slice, body_slice, residual_slice, n_sink, n_body, n_residual


def join_regions(
    sink_slice: torch.Tensor,
    body_slice: torch.Tensor,
    residual_slice: torch.Tensor,
) -> torch.Tensor:
    """Concatenate (sink, body, residual) back into ``[B, Hkv, T, D]`` along T."""
    return torch.cat([sink_slice, body_slice, residual_slice], dim=-2)


class Quantizer(abc.ABC):
    """Abstract KV-cache quantizer.

    Subclasses set the class attribute ``name`` (short registry id) and implement
    :meth:`quantize` and :meth:`dequantize`. K, V are ``[B, Hkv, T, D]`` bf16/fp16
    tensors on CUDA (when available) else CPU; head_dim D=128 and group_size
    G=128 by default.

    State contract: :meth:`quantize` returns a dict containing low-bit packed
    codes (uint8) plus aux scales/zeros, and keeps the fp16 sink/residual slices
    verbatim. :meth:`dequantize` reconstructs in the ORIGINAL frame (rotation
    methods apply the inverse Hadamard) at the input shape/dtype.

    Fidelity: each subclass declares :attr:`fidelity` (``"faithful"`` or
    ``"approximate"``) and, when approximate, a :attr:`deltas` mapping describing
    where it diverges from the published method. The benchmark reports these
    alongside every metric so methods are compared honestly (an approximate
    implementation's numbers are not held against the published method).
    """

    name: str = "base"

    #: Fidelity of this implementation to the method's published form:
    #: ``"faithful"`` (numerically matches the paper / reference implementation)
    #: or ``"approximate"`` (deliberately simplified -- see :attr:`deltas`).
    #: Defaults to ``"approximate"`` so a method must EXPLICITLY claim
    #: faithfulness; an un-annotated new method is never silently over-claimed.
    fidelity: str = "approximate"

    #: Per-method notes on where an ``"approximate"`` implementation diverges
    #: from the published method. Maps a short key -> human-readable delta.
    #: Empty for faithful methods.
    deltas: Dict[str, str] = {}

    def __init__(
        self,
        k_bits: int = 2,
        v_bits: int = 2,
        group_size: int = 128,
        sink: int = 0,
        residual: int = 0,
        **kw: Any,
    ) -> None:
        self.k_bits = int(k_bits)
        self.v_bits = int(v_bits)
        self.group_size = int(group_size)
        self.sink = int(sink)
        self.residual = int(residual)

    # -- subclass API -------------------------------------------------------
    @abc.abstractmethod
    def quantize(self, K: torch.Tensor, V: torch.Tensor) -> Dict[str, Any]:
        """Quantize K, V -> packed-state dict (codes + aux; fp16 sink/residual)."""
        raise NotImplementedError

    @abc.abstractmethod
    def dequantize(self, state: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct (K_hat, V_hat) in the original frame, same shape/dtype."""
        raise NotImplementedError

    # -- convenience --------------------------------------------------------
    def quantize_dequantize(
        self, K: torch.Tensor, V: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``dequantize(quantize(K, V))`` round trip."""
        return self.dequantize(self.quantize(K, V))

    @abc.abstractmethod
    def bits_per_element(self, K: torch.Tensor, V: torch.Tensor) -> float:
        """PAPER bit-budget accounting: low-bit codes + FP8 scales + FP16 zeros
        per G-group (KVarN~2.3, KIVI~2.3, fp16=16). See SPEC notes."""
        raise NotImplementedError

    # -- shared three-region helpers ---------------------------------------
    def _split(
        self, X: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
        return split_regions(X, self.sink, self.residual)

    @staticmethod
    def _join(
        sink_slice: torch.Tensor,
        body_slice: torch.Tensor,
        residual_slice: torch.Tensor,
    ) -> torch.Tensor:
        return join_regions(sink_slice, body_slice, residual_slice)

    # -- shared quant/dequant boilerplate ----------------------------------
    def _make_state_header(
        self,
        sink_slice: torch.Tensor,
        residual_slice: torch.Tensor,
        n_body: int,
        dtype: torch.dtype,
        bits: int,
        **extra: Any,
    ) -> Dict[str, Any]:
        """Build the COMMON quantizer state-dict header, merging ``extra`` keys.

        Every method's ``_quant_*`` state carries the same five universal keys --
        the fp16 ``sink``/``residual`` slices kept verbatim, the body length
        ``n_body``, the original ``dtype`` and the ``bits`` width -- plus its own
        method-specific keys passed via ``**extra``. The sink/residual slices and
        ``n_body`` come straight from the caller's existing :meth:`_split` result,
        so no second split runs.

        The returned dict is exactly::

            {"sink": sink_slice, "residual": residual_slice,
             "n_body": n_body, "dtype": dtype, "bits": bits, **extra}

        Method bodies then mutate it (adding ``packed`` etc.) just as they do now.
        """
        st: Dict[str, Any] = {
            "sink": sink_slice,
            "residual": residual_slice,
            "n_body": n_body,
            "dtype": dtype,
            "bits": bits,
        }
        st.update(extra)
        return st

    def _dequant_prologue(self, st: Dict[str, Any]):
        """Handle the two universal ``_dequant_*`` early-return cases.

        Reproduces, byte-for-byte, the guard every quantizer opens with:

          * passthrough (fp16 identity body): ``"passthrough" in st`` ->
            ``_join(sink, st["passthrough"], residual)``;
          * empty cache (no quantized body): ``st["packed"] is None`` ->
            ``_join(sink, sink[..., :0, :], residual)`` (a zero-length T slice).

        Returns the joined tensor for those cases, or ``None`` to signal the
        caller to continue with its method-specific dequant body. The rotation
        kwarg of the KVarN dequant paths is irrelevant here (both branches are
        rotation-independent), so it factors out cleanly.
        """
        if "passthrough" in st:
            return self._join(st["sink"], st["passthrough"], st["residual"])
        if st["packed"] is None:
            empty = st["sink"][..., :0, :]
            return self._join(st["sink"], empty, st["residual"])
        return None

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"{self.__class__.__name__}(name={self.name!r}, k_bits={self.k_bits}, "
            f"v_bits={self.v_bits}, group_size={self.group_size}, "
            f"sink={self.sink}, residual={self.residual})"
        )
