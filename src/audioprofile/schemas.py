"""Versioned AudioProfile contract.

Every classification field carries a confidence and an explicit abstain state,
mirroring the contract described in AGIGO's Phase 1.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0"


class Prediction(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    abstain: bool = False


class AudioQuality(BaseModel):
    """Multi-label: several conditions can hold at once (e.g. noisy AND clipped)."""

    noise: float = Field(ge=0.0, le=1.0)
    clipping: float = Field(ge=0.0, le=1.0)
    music: float = Field(ge=0.0, le=1.0)
    silence: float = Field(ge=0.0, le=1.0)


class AudioProfile(BaseModel):
    schema_version: str = SCHEMA_VERSION
    language: Prediction
    spoof: Prediction
    endpoint: Prediction
    audio_quality: AudioQuality
    duration_s: float = Field(ge=0.0)
    processing_ms: float = Field(ge=0.0)
