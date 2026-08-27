"""Frozen WavLM backbone. One forward pass, all hidden layers exposed.

The encoder is a feature extractor: frozen parameters, eval mode,
inference_mode. Nothing here is ever trained.
"""
from __future__ import annotations

import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModel


class FrozenBackbone:
    def __init__(self, name: str = "microsoft/wavlm-base-plus", sample_rate: int = 16000):
        self.name = name
        self.sample_rate = sample_rate
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.hidden_size = self.model.config.hidden_size
        self.num_layers = self.model.config.num_hidden_layers

    @torch.inference_mode()
    def hidden_states(self, audio: np.ndarray | torch.Tensor) -> list[torch.Tensor]:
        """Return [layer_0 .. layer_N] hidden states, each [1, T, H].

        layer_0 is the CNN feature-projection output, 1..N the transformer layers.
        """
        if isinstance(audio, np.ndarray):
            inputs = self.feature_extractor(
                audio, sampling_rate=self.sample_rate, return_tensors="pt"
            )
            input_values = inputs.input_values
        else:
            input_values = audio if audio.ndim == 2 else audio.unsqueeze(0)
        out = self.model(input_values, output_hidden_states=True)
        return list(out.hidden_states)

    @torch.inference_mode()
    def pooled_layers(
        self, audio: np.ndarray, layers: list[int], pooling: str = "mean"
    ) -> dict[int, np.ndarray]:
        """Pooled embedding per requested layer: {layer: [H] or [2H]} (development cache)."""
        from .pooling import pool

        hs = self.hidden_states(audio)
        return {l: pool(hs[l], pooling).squeeze(0).cpu().numpy() for l in layers}
