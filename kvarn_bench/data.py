"""kvarn_bench.data — KV tensor sources.

Two generators:

  make_synthetic_kv(...)   heavy-tailed per-token norms + persistent K outlier
                           channels, fully seeded and reproducible.
  capture_real_kv(...)     one HF forward pass, capturing per-layer K,V via
                           hooks; degrades gracefully (clear error) if
                           transformers / the model are unavailable.

Tensor convention everywhere: K, V are ``[B, Hkv, T, D]`` (batch, num_kv_heads,
seq_len, head_dim), bf16/fp16, on CUDA when available else CPU.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

# Per-model KV geometry (num_kv_heads, head_dim) -- see SPEC model_configs.
MODEL_CONFIGS: Dict[str, Dict[str, int]] = {
    "Qwen/Qwen3-4B": {"num_layers": 36, "num_heads": 32, "num_kv_heads": 8, "head_dim": 128},
    "meta-llama/Llama-3.2-1B": {"num_layers": 16, "num_heads": 32, "num_kv_heads": 8, "head_dim": 64},
    "meta-llama/Llama-3.1-8B-Instruct": {"num_layers": 32, "num_heads": 32, "num_kv_heads": 8, "head_dim": 128},
    "microsoft/phi-4": {"num_layers": 40, "num_heads": 40, "num_kv_heads": 10, "head_dim": 128},
}

# Default geometry used by the synthetic generator (Qwen3-4B layout).
QWEN3_4B = {"Hkv": 8, "D": 128}


def _resolve_device(device: Optional[str | torch.device]) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_synthetic_kv(
    B: int = 1,
    Hkv: int = QWEN3_4B["Hkv"],
    T: int = 2048,
    D: int = QWEN3_4B["D"],
    seed: int = 0,
    outlier_channels: int = 3,
    channel_gain: float = 8.0,
    token_lognormal_sigma: float = 1.0,
    device: Optional[str | torch.device] = None,
    dtype: torch.dtype = torch.float16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Synthetic K, V with heavy-tailed per-token norms and K channel outliers.

    Construction (fully seeded, no wall-clock / unseeded RNG):
      1. directions: ``randn`` then L2-normalize per token over head_dim.
      2. per-token norm: ``lognormal(sigma=token_lognormal_sigma)`` -> heavy
         right tail in token magnitude (the E_M / token-scale phenomenon).
      3. K outlier channels: ``outlier_channels`` channel indices (deterministic
         from ``seed``, SHARED across batch/head so the structure is *persistent*)
         are scaled by ``channel_gain`` -> the per-channel outlier structure that
         per-channel quantization must isolate.

    V is generated the same way but WITHOUT the injected channel outliers (V's
    problematic axis is per-token, not per-channel).

    Args:
        B, Hkv, T, D: tensor shape [B, Hkv, T, D].
        seed:         master seed for all randomness.
        outlier_channels: number of persistent high-variance K channels.
        channel_gain: multiplicative gain applied to those channels.
        token_lognormal_sigma: sigma of the lognormal per-token norm.
        device:       target device (CUDA if available else CPU when None).
        dtype:        fp16 (default) or bf16.

    Returns:
        (K, V) each ``[B, Hkv, T, D]`` of dtype ``dtype`` on ``device``.
    """
    dev = _resolve_device(device)
    g = torch.Generator(device="cpu").manual_seed(int(seed))

    def _stream(inject_outliers: bool, sub_seed: int) -> torch.Tensor:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) * 100003 + sub_seed)
        # directions [B,Hkv,T,D] -> unit vectors over head_dim
        dirs = torch.randn(B, Hkv, T, D, generator=gen, dtype=torch.float32)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        # heavy-tailed per-token norms via lognormal
        z = torch.randn(B, Hkv, T, 1, generator=gen, dtype=torch.float32)
        norms = torch.exp(token_lognormal_sigma * z)
        x = dirs * norms
        if inject_outliers and outlier_channels > 0:
            # deterministic persistent outlier channel indices (shared across B/Hkv)
            perm = torch.randperm(D, generator=g)
            chans = perm[:outlier_channels]
            gain = torch.ones(D, dtype=torch.float32)
            gain[chans] = channel_gain
            x = x * gain.view(1, 1, 1, D)
        return x

    K = _stream(inject_outliers=True, sub_seed=1)
    V = _stream(inject_outliers=False, sub_seed=2)
    return K.to(device=dev, dtype=dtype), V.to(device=dev, dtype=dtype)


def capture_real_kv(
    model_id: str = "Qwen/Qwen3-4B",
    seqlen: int = 2048,
    device: Optional[str | torch.device] = None,
    dtype: torch.dtype = torch.float16,
    fallback_model_id: str = "meta-llama/Llama-3.2-1B",
    prompt: Optional[str] = None,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Capture per-layer K, V from ONE HF forward pass via attention hooks.

    Runs a single forward pass of a small HF causal-LM, hooking each attention
    module to capture the post-projection (post-RoPE) K and V at KV-head
    granularity, and returns them stacked across layers.

    Degrades gracefully: if ``transformers`` is missing or the model cannot be
    loaded, raises ``RuntimeError`` with a clear message so callers can fall back
    to :func:`make_synthetic_kv`.

    Args:
        model_id:          primary HF model id (default Qwen/Qwen3-4B).
        seqlen:            target sequence length T (input is padded/truncated).
        device:            target device (CUDA if available else CPU when None).
        dtype:             fp16 (default) or bf16.
        fallback_model_id: tried if the primary id fails to load.
        prompt:            optional text; a deterministic filler is used if None.
        seed:              seed for any sampling / filler construction.

    Returns:
        (K, V) each ``[num_layers, Hkv, T, D]`` (B folded out; one sequence),
        dtype ``dtype`` on ``device``.

    Raises:
        RuntimeError: if transformers/model are unavailable (message is explicit).
    """
    dev = _resolve_device(device)
    try:
        import transformers  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "capture_real_kv requires the 'transformers' package, which is not "
            f"available ({exc!r}). Install transformers or use make_synthetic_kv()."
        ) from exc

    last_err: Optional[Exception] = None
    # Try the requested model, then UNGATED fallbacks (no HF auth needed).
    candidates = [model_id, fallback_model_id,
                  "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]
    seen: set = set()
    for mid in candidates:
        if mid is None or mid in seen:
            continue
        seen.add(mid)
        try:
            return _capture_from_model(mid, seqlen, dev, dtype, prompt, seed)
        except Exception as exc:  # pragma: no cover - environment dependent
            last_err = exc
            continue
    raise RuntimeError(
        "capture_real_kv could not load any model "
        f"({model_id!r} then {fallback_model_id!r}): {last_err!r}. "
        "Check network/HF auth/VRAM, or use make_synthetic_kv()."
    )


def _capture_from_model(
    model_id: str,
    seqlen: int,
    dev: torch.device,
    dtype: torch.dtype,
    prompt: Optional[str],
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(int(seed))
    tok = AutoTokenizer.from_pretrained(model_id)
    # transformers >=5 renamed `torch_dtype` -> `dtype`; support both.
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    model = model.to(dev)
    model.eval()

    cfg = model.config
    n_kv = getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads"))
    head_dim = getattr(cfg, "head_dim", None)
    if head_dim is None:
        head_dim = cfg.hidden_size // cfg.num_attention_heads

    if prompt is None:
        # deterministic filler text long enough to reach seqlen tokens
        prompt = ("The quick brown fox jumps over the lazy dog. " * 4096)
    enc = tok(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=seqlen,
    )
    input_ids = enc["input_ids"].to(dev)
    T = input_ids.shape[1]

    # Read the ACTUAL KV cache (post-RoPE K, V) via use_cache. This is far more
    # robust than activation hooks across transformers versions (modern decoder
    # layers call self_attn with hidden_states as a KEYWORD, so forward-hook
    # positional inputs are empty), and it is exactly the cache tensor that real
    # inference quantizes.
    with torch.no_grad():
        out = model(input_ids, use_cache=True)
    cache = out.past_key_values

    def _layers_from_cache(c):
        # Return a list of (k, v) per layer, each [B, n_kv, T, head_dim].
        if hasattr(c, "to_legacy_cache"):
            try:
                leg = c.to_legacy_cache()
                if leg:
                    return [(kv[0], kv[1]) for kv in leg]
            except Exception:
                pass
        if getattr(c, "layers", None) is not None:
            pairs_l = []
            for layer in c.layers:
                k = getattr(layer, "keys", None)
                v = getattr(layer, "values", None)
                if k is not None and v is not None:
                    pairs_l.append((k, v))
            if pairs_l:
                return pairs_l
        if hasattr(c, "key_cache") and hasattr(c, "value_cache"):
            return list(zip(c.key_cache, c.value_cache))
        return [(kv[0], kv[1]) for kv in c]  # legacy tuple-of-tuples

    pairs = _layers_from_cache(cache)
    if not pairs:
        raise RuntimeError(
            f"capture_real_kv: could not extract a KV cache from {model_id!r}."
        )
    # stack [num_layers, B, n_kv, T, D] then fold B (single sequence) -> [L, n_kv, T, D]
    Ks = torch.stack([p[0].detach().to("cpu") for p in pairs], dim=0)  # [L,B,n_kv,T,D]
    Vs = torch.stack([p[1].detach().to("cpu") for p in pairs], dim=0)
    L, B, n_kv2, Tloc, D2 = Ks.shape
    K = Ks.reshape(L * B, n_kv2, Tloc, D2)  # treat (L*B) as the layer/batch axis
    V = Vs.reshape(L * B, n_kv2, Tloc, D2)
    return K.to(device=dev, dtype=dtype), V.to(device=dev, dtype=dtype)
