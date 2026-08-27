"""Task losses with partial-label support.

A batch only ever contributes loss for tasks whose labels exist; multi-task
training uses task-specific batches, so each step touches exactly one head.
"""
from __future__ import annotations

import torch
from torch import nn


def task_loss(task_type: str, logits: torch.Tensor, targets: torch.Tensor,
              pos_weight: torch.Tensor | None = None) -> torch.Tensor:
    if task_type == "multiclass":
        return nn.functional.cross_entropy(logits, targets)
    if task_type == "multilabel":
        return nn.functional.binary_cross_entropy_with_logits(
            logits, targets.float(), pos_weight=pos_weight
        )
    raise ValueError(f"Unknown task type: {task_type!r}")
