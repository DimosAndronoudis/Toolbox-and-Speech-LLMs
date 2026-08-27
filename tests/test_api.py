import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    from api.main import app

    with TestClient(app) as c:
        yield c


def _wav_bytes(seconds=1.0, sr=16000):
    audio = (np.random.default_rng(0).standard_normal(int(sr * seconds)) * 0.1).astype(
        np.float32
    )
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    body = r.json()
    assert body["model"] and "tasks" in body and body["profile_version"]


def test_audio_profile_valid_wav(client):
    r = client.post("/audio-profile",
                    files={"file": ("a.wav", _wav_bytes(), "audio/wav")})
    assert r.status_code == 200
    body = r.json()
    assert body["schema_version"] == "1.0"
    for field in ["language", "spoof", "endpoint"]:
        assert 0.0 <= body[field]["confidence"] <= 1.0
        assert isinstance(body[field]["abstain"], bool)
    assert set(body["audio_quality"]) == {"noise", "clipping", "music", "silence"}
    assert body["processing_ms"] > 0


def test_audio_profile_invalid_audio(client):
    r = client.post("/audio-profile",
                    files={"file": ("junk.wav", b"this is not audio", "audio/wav")})
    assert r.status_code == 400
