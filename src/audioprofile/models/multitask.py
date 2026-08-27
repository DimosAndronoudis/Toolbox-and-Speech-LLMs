"""The shared architecture: ONE encoder forward pass feeds every head.

Each task reads its own configured encoder layer (layer probing decides which),
gets pooled, and goes through its lightweight head.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .backbone import FrozenBackbone
from .heads import build_heads
from .pooling import pool


class MultiTaskModel(nn.Module):
    def __init__(self, cfg, backbone: FrozenBackbone | None = None):
        super().__init__()
        self.cfg = cfg
        self.backbone = backbone or FrozenBackbone(cfg.backbone.name, cfg.backbone.sample_rate)
        self.heads = build_heads(cfg)
        self.task_layers = {task: cfg.tasks[task]["layer"] for task in cfg.tasks}
        self.pooling = cfg.pooling.method

    def forward_from_hidden(self, hidden_states: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        """Heads only — used both in production forward and for ONNX head export."""
        logits = {}
        for task, head in self.heads.items():
            pooled = pool(hidden_states[self.task_layers[task]], self.pooling)
            logits[task] = head(pooled)
        return logits

    @torch.inference_mode()
    def forward(self, audio: np.ndarray) -> dict[str, torch.Tensor]:
        """audio waveform -> ONE encoder pass -> all task logits."""
        hidden_states = self.backbone.hidden_states(audio)
        return self.forward_from_hidden(hidden_states)

    @torch.inference_mode()
    def forward_specialist(self, audio: np.ndarray, task: str) -> torch.Tensor:
        """Baseline for the specialists-vs-shared benchmark: one full encoder
        pass serving a single head (called once per task = N passes)."""
        hidden_states = self.backbone.hidden_states(audio)
        pooled = pool(hidden_states[self.task_layers[task]], self.pooling)
        return self.heads[task](pooled)

    def save_heads(self, path) -> None:
        torch.save(self.heads.state_dict(), path)

    def load_heads(self, path) -> None:
        self.heads.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.heads.eval()
