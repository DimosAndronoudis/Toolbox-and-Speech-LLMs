"""ONNX export of the full shared model (encoder + all heads, one graph).

The exported graph takes a raw [1, T] waveform and returns every task's
logits, so ONNX Runtime reproduces exactly the one-pass production path.
Always validate PyTorch ≈ ONNX before benchmarking (tests/test_onnx.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


class ExportWrapper(nn.Module):
    """torch.onnx needs a Module with tensor-in/tensor-out forward."""

    def __init__(self, model):
        super().__init__()
        self.encoder = model.backbone.model
        self.heads = model.heads
        self.task_layers = model.task_layers
        self.pooling = model.pooling
        self.tasks = list(model.heads.keys())

    def forward(self, input_values: torch.Tensor):
        from .models.pooling import pool

        # zero-mean unit-var normalization, matching the HF feature extractor,
        # so the ONNX graph accepts raw waveforms
        x = input_values - input_values.mean(dim=1, keepdim=True)
        x = x / torch.sqrt(x.var(dim=1, unbiased=False, keepdim=True) + 1e-7)
        hs = self.encoder(x, output_hidden_states=True).hidden_states
        return tuple(
            self.heads[t](pool(hs[self.task_layers[t]], self.pooling)) for t in self.tasks
        )


def export(model, path: str | Path, sample_rate: int = 16000) -> list[str]:
    wrapper = ExportWrapper(model).eval()
    dummy = torch.randn(1, sample_rate * 3)
    output_names = [f"logits_{t}" for t in wrapper.tasks]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(path),
        input_names=["input_values"],
        output_names=output_names,
        dynamic_axes={"input_values": {1: "num_samples"}},
        opset_version=17,
        dynamo=False,
    )
    return wrapper.tasks


def onnx_logits(session, audio: np.ndarray) -> list[np.ndarray]:
    """Run an onnxruntime session on a [T] waveform."""
    x = audio[np.newaxis, :].astype(np.float32)
    return session.run(None, {"input_values": x})
