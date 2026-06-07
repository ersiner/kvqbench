"""Shared runtime helpers for the kvarn_bench experiments (arg access, device, seeding)."""

from __future__ import annotations

from typing import Any, Optional

import torch


def get_arg(args: Any, key: str, default: Any) -> Any:
    if args is None:
        return default
    if isinstance(args, dict):
        return args.get(key, default)
    return getattr(args, key, default)


def resolve_device(device: Optional[Any]) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    """Seed all RNGs explicitly (no wall-clock, no unseeded RNG)."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
