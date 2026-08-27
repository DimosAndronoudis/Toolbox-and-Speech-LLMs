import io

import numpy as np
import soundfile as sf

from audioprofile.preprocessing import load_audio, resample, to_mono


def _wav_bytes(audio, sr):
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    return buf.getvalue()


def test_mono_conversion():
    stereo = np.random.randn(1000, 2).astype(np.float32)
    mono = to_mono(stereo)
    assert mono.shape == (1000,)


def test_resample_halves_length():
    x = np.random.randn(32000).astype(np.float32)
    y = resample(x, 32000, 16000)
    assert abs(len(y) - 16000) <= 1


def test_load_audio_from_bytes_resamples_and_is_float32():
    audio = np.random.randn(44100).astype(np.float32) * 0.1  # 1 s @ 44.1 kHz
    out = load_audio(_wav_bytes(audio, 44100))
    assert out.dtype == np.float32
    assert abs(len(out) - 16000) <= 2


def test_max_duration_truncates():
    audio = np.random.randn(16000 * 5).astype(np.float32) * 0.1
    out = load_audio(_wav_bytes(audio, 16000), max_duration_s=2.0)
    assert len(out) == 32000
