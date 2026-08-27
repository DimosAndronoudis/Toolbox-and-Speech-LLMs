"""End-to-end production inference: audio -> ONE encoder pass -> AudioProfile."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .config import Config, load_config
from .models.multitask import MultiTaskModel
from .preprocessing import load_audio
from .schemas import AudioProfile, AudioQuality, Prediction


class AudioProfiler:
    def __init__(self, cfg: Config | None = None, heads_path: str | Path | None = None):
        self.cfg = cfg or load_config()
        self.model = MultiTaskModel(self.cfg)
        heads_path = heads_path or Path(self.cfg.paths.models) / "heads.pt"
        if Path(heads_path).exists():
            self.model.load_heads(heads_path)
        self.model.eval()

    def _classify(self, task: str, logits: torch.Tensor) -> Prediction:
        tcfg = self.cfg.tasks[task]
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        conf, idx = probs.max(dim=-1)
        conf = float(conf)
        abstain = conf < tcfg["abstain_threshold"]
        return Prediction(
            label="unknown" if abstain else tcfg["labels"][int(idx)],
            confidence=conf,
            abstain=abstain,
        )

    def profile(self, source: str | Path | bytes | np.ndarray) -> AudioProfile:
        if isinstance(source, np.ndarray):
            audio = source.astype(np.float32)
        else:
            audio = load_audio(source, self.cfg.backbone.sample_rate,
                               self.cfg.backbone.max_duration_s)
        start = time.perf_counter()
        logits = self.model(audio)
        elapsed_ms = (time.perf_counter() - start) * 1000

        quality_probs = torch.sigmoid(logits["quality"]).squeeze(0)
        quality_labels = self.cfg.tasks["quality"]["labels"]
        return AudioProfile(
            schema_version=self.cfg.profile.schema_version,
            language=self._classify("language", logits["language"]),
            spoof=self._classify("spoof", logits["spoof"]),
            endpoint=self._classify("endpoint", logits["endpoint"]),
            audio_quality=AudioQuality(
                **{l: float(quality_probs[i]) for i, l in enumerate(quality_labels)}
            ),
            duration_s=len(audio) / self.cfg.backbone.sample_rate,
            processing_ms=elapsed_ms,
        )
