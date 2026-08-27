"""One generic lightweight head reused by every task."""
from __future__ import annotations

import torch
from torch import nn


class TaskHead(nn.Module):
    """input -> Linear -> GELU -> Dropout -> Linear -> logits."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_heads(cfg) -> nn.ModuleDict:
    """Build one head per configured task from the YAML config."""
    from .pooling import pooled_dim

    input_dim = pooled_dim(cfg.backbone.hidden_size, cfg.pooling.method)
    heads = nn.ModuleDict()
    for task, tcfg in cfg.tasks.items():
        heads[task] = TaskHead(
            input_dim=input_dim,
            output_dim=len(tcfg["labels"]),
            hidden_dim=cfg.heads.hidden_dim,
            dropout=cfg.heads.dropout,
        )
    return heads
