import pytest
from pydantic import ValidationError

from audioprofile.schemas import AudioProfile, AudioQuality, Prediction


def _profile(**overrides):
    base = dict(
        language=Prediction(label="en", confidence=0.96),
        spoof=Prediction(label="bonafide", confidence=0.93),
        endpoint=Prediction(label="finished", confidence=0.89),
        audio_quality=AudioQuality(noise=0.1, clipping=0.0, music=0.0, silence=0.0),
        duration_s=3.0,
        processing_ms=90.0,
    )
    base.update(overrides)
    return AudioProfile(**base)


def test_valid_profile_serializes_with_version():
    p = _profile()
    d = p.model_dump()
    assert d["schema_version"] == "1.0"
    assert d["language"]["abstain"] is False


def test_confidence_out_of_range_rejected():
    with pytest.raises(ValidationError):
        Prediction(label="en", confidence=1.5)


def test_negative_processing_time_rejected():
    with pytest.raises(ValidationError):
        _profile(processing_ms=-1.0)
