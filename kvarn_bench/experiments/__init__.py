"""kvarn_bench.experiments — tensor-level experiment modules.

Each experiment module exposes ``run(args, device) -> dict`` (JSON-serializable)
and writes nothing itself (the harness saves results). Modules:

    exp1_reconstruction  reconstruction error vs bit-width (SPEC experiments[0])
    exp2_accumulation    error accumulation over pseudo-decode (experiments[1])
    exp3_outliers        token-scale outlier analysis (experiments[2])
    exp4_throughput      GPU throughput & memory microbenchmark (experiments[3])
"""

from __future__ import annotations

__all__ = [
    "exp1_reconstruction",
    "exp2_accumulation",
    "exp3_outliers",
    "exp4_throughput",
]
