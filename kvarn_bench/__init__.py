"""kvarn_bench — tensor-level KV-cache quantization benchmark suite.

Shared library for reproducing the KVarN paper's tensor/kernel-level
experiments (reconstruction error, error accumulation, outlier analysis,
throughput/memory) against a registry of quantizer baselines.

Public surface:
    common     -- hadamard, low-bit packing, RTN, variance_normalize, metrics
    data       -- synthetic + real KV tensor generators
    methods    -- Quantizer ABC + REGISTRY (build/list_methods)
"""

from __future__ import annotations

__all__ = ["common", "data", "methods"]

__version__ = "0.1.0"
