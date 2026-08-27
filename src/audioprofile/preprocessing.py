"""Audio preprocessing: every dataset goes through the same path.

file -> decode -> mono -> resample 16 kHz -> float32, optionally truncated.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16000


def to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return audio


def resample(audio: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    g = np.gcd(orig_sr, target_sr)
    return resample_poly(audio, target_sr // g, orig_sr // g)


def load_audio(
    source: str | Path | bytes,
    target_sr: int = TARGET_SR,
    max_duration_s: float | None = None,
) -> np.ndarray:
    """Load audio from a path or raw bytes into mono float32 at target_sr."""
    if isinstance(source, bytes):
        audio, orig_sr = sf.read(io.BytesIO(source), dtype="float32", always_2d=False)
    else:
        audio, orig_sr = sf.read(str(source), dtype="float32", always_2d=False)
    audio = to_mono(np.asarray(audio))
    audio = resample(audio, orig_sr, target_sr)
    if max_duration_s is not None:
        audio = audio[: int(max_duration_s * target_sr)]
    return np.ascontiguousarray(audio, dtype=np.float32)
