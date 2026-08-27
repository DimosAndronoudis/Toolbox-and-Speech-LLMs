"""Temporal pooling, independent of task heads."""
from __future__ import annotations

import torch


def mean_pool(x: torch.Tensor) -> torch.Tensor:
    return x.mean(dim=1)


def mean_std_pool(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([x.mean(dim=1), x.std(dim=1)], dim=-1)


_POOLERS = {"mean": mean_pool, "mean_std": mean_std_pool}


def pool(x: torch.Tensor, method: str = "mean") -> torch.Tensor:
    """[B, T, H] -> [B, H] (mean) or [B, 2H] (mean_std)."""
    try:
        return _POOLERS[method](x)
    except KeyError:
        raise ValueError(f"Unknown pooling method: {method!r}") from None


def pooled_dim(hidden_size: int, method: str = "mean") -> int:
    return hidden_size * (2 if method == "mean_std" else 1)
