"""Generate a small synthetic development dataset.

Purpose: let the ENTIRE pipeline (cache -> train -> probe -> multitask -> ONNX
-> API) run end to end on a laptop with zero downloads, with enough per-class
acoustic structure that heads demonstrably learn (metrics >> chance). These are
pseudo-speech signals, NOT real speech: all metrics on them are labeled
smoke-scale. Real datasets are wired in scripts/prepare_real_data.py.

Per-task signal design:
  language  four "pseudo-languages" differing in F0 register + syllable rate
  spoof     bonafide has natural jitter/shimmer; synthetic is perfectly periodic
  quality   independent noise / clipping / music / silence corruptions (multi-label)
  endpoint  finished = falling F0 + trailing silence; continue = cut mid-syllable
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audioprofile.data.manifest import Sample, write_manifest  # noqa: E402

SR = 16000
OUT = ROOT / "data" / "dev"
MANIFESTS = ROOT / "data" / "manifests"


def pseudo_speech(rng, dur_s=2.5, f0=140.0, syllable_rate=4.0, jitter=0.02,
                  shimmer=0.15, fall_at_end=False, cut_mid=False):
    """Harmonic 'voice' with syllable-like amplitude envelope."""
    n = int(dur_s * SR)
    t = np.arange(n) / SR
    f0_track = np.full(n, f0)
    if jitter > 0:
        wobble = rng.standard_normal(n // 160 + 1)
        wobble = np.repeat(wobble, 160)[:n]
        f0_track = f0_track * (1 + jitter * wobble)
    if fall_at_end:
        fall = np.linspace(1.0, 0.6, n)
        f0_track = f0_track * fall
    phase = 2 * np.pi * np.cumsum(f0_track) / SR
    voice = np.zeros(n)
    for h, amp in [(1, 1.0), (2, 0.5), (3, 0.3), (4, 0.15)]:
        voice += amp * np.sin(h * phase)
    # syllable envelope
    env = 0.5 * (1 + np.sin(2 * np.pi * syllable_rate * t + rng.uniform(0, 2 * np.pi)))
    env = env ** 1.5
    if shimmer > 0:
        env *= 1 + shimmer * np.repeat(rng.standard_normal(n // 320 + 1), 320)[:n]
    sig = voice * np.clip(env, 0, None)
    if cut_mid:
        # stop abruptly in the middle of a high-energy syllable: no future audio
        peak_zone = np.where(env[n // 2:] > 0.8)[0]
        cut = n // 2 + (peak_zone[0] if len(peak_zone) else n // 4)
        sig = sig[:cut]
    else:
        sig = np.concatenate([sig, np.zeros(int(0.4 * SR))])  # trailing silence
    sig = sig / (np.abs(sig).max() + 1e-9) * 0.6
    return sig.astype(np.float32)


def add_noise(sig, rng, snr_db=8):
    noise = rng.standard_normal(len(sig)).astype(np.float32)
    sig_pow, noise_pow = np.mean(sig ** 2), np.mean(noise ** 2)
    noise *= np.sqrt(sig_pow / (noise_pow * 10 ** (snr_db / 10)))
    return sig + noise


def add_clipping(sig, factor=4.0):
    return np.clip(sig * factor, -0.9, 0.9)


def add_music(sig, rng, level=0.4):
    t = np.arange(len(sig)) / SR
    root = rng.choice([196.0, 220.0, 262.0])
    chord = sum(np.sin(2 * np.pi * f * t) for f in [root, root * 1.25, root * 1.5])
    return sig + level * (chord / 3).astype(np.float32)


def make_silence(sig, rng):
    keep = int(0.15 * len(sig))
    out = np.zeros_like(sig)
    start = rng.integers(0, len(sig) - keep)
    out[start:start + keep] = sig[start:start + keep] * 0.1
    return out


def save(task, idx, sig):
    d = OUT / task
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{task}_{idx:04d}.wav"
    sf.write(path, sig, SR)
    return str(path.relative_to(ROOT)).replace("\\", "/")


LANGS = {  # pseudo-language identities: overlapping parameter ranges on purpose,
    # so classes are learnable but NOT trivially separable
    "en": dict(f0=130, syllable_rate=3.2),
    "de": dict(f0=160, syllable_rate=4.2),
    "fr": dict(f0=190, syllable_rate=5.2),
    "it": dict(f0=220, syllable_rate=6.2),
}


def split_of(i, n):  # deterministic 80/20
    return "train" if i < int(0.8 * n) else "val"


def main(per_class=24, seed=42):
    rng = np.random.default_rng(seed)
    idx = 0

    lang_samples = []
    for lang, p in LANGS.items():
        for i in range(per_class):
            sig = pseudo_speech(rng, dur_s=rng.uniform(2.0, 3.0),
                                f0=p["f0"] * rng.uniform(0.80, 1.25),
                                syllable_rate=p["syllable_rate"] * rng.uniform(0.78, 1.28))
            sig = add_noise(sig, rng, snr_db=rng.uniform(12, 25))  # channel variability
            lang_samples.append(Sample(f"language_{idx:04d}", save("language", idx, sig),
                                       split_of(i, per_class), {"language": lang}))
            idx += 1
    write_manifest(lang_samples, MANIFESTS / "language.jsonl")

    spoof_samples = []
    for label, (jit_lo, jit_hi, shim) in {"bonafide": (0.008, 0.03, 0.12),
                                          "synthetic": (0.0, 0.002, 0.0)}.items():
        for i in range(per_class * 2):
            sig = pseudo_speech(rng, f0=rng.uniform(100, 300),
                                syllable_rate=rng.uniform(3, 8),
                                jitter=rng.uniform(jit_lo, jit_hi), shimmer=shim)
            sig = add_noise(sig, rng, snr_db=rng.uniform(15, 30))
            spoof_samples.append(Sample(f"spoof_{idx:04d}", save("spoof", idx, sig),
                                        split_of(i, per_class * 2), {"spoof": label}))
            idx += 1
    write_manifest(spoof_samples, MANIFESTS / "spoof.jsonl")

    quality_samples = []
    n_q = per_class * 3
    for i in range(n_q):
        sig = pseudo_speech(rng, f0=rng.uniform(100, 300), syllable_rate=rng.uniform(3, 8))
        labels = {"noise": 0, "clipping": 0, "music": 0, "silence": 0}
        if rng.random() < 0.4:
            sig, labels["noise"] = add_noise(sig, rng, snr_db=rng.uniform(3, 15)), 1
        if rng.random() < 0.3:
            sig, labels["clipping"] = add_clipping(sig, factor=rng.uniform(1.6, 4.0)), 1
        if rng.random() < 0.3:
            sig, labels["music"] = add_music(sig, rng, level=rng.uniform(0.15, 0.45)), 1
        if not any(labels.values()) and rng.random() < 0.5:
            sig, labels["silence"] = make_silence(sig, rng), 1
        sig = np.clip(sig, -1, 1)
        quality_samples.append(Sample(f"quality_{idx:04d}", save("quality", idx, sig),
                                      split_of(i, n_q), {"quality": labels}))
        idx += 1
    write_manifest(quality_samples, MANIFESTS / "quality.jsonl")

    ep_samples = []
    for label, kw in {"finished": dict(fall_at_end=True, cut_mid=False),
                      "continue": dict(fall_at_end=False, cut_mid=True)}.items():
        for i in range(per_class * 2):
            sig = pseudo_speech(rng, f0=rng.uniform(100, 300),
                                syllable_rate=rng.uniform(3, 8), **kw)
            sig = add_noise(sig, rng, snr_db=rng.uniform(12, 25))
            ep_samples.append(Sample(f"endpoint_{idx:04d}", save("endpoint", idx, sig),
                                     split_of(i, per_class * 2), {"endpoint": label}))
            idx += 1
    write_manifest(ep_samples, MANIFESTS / "endpoint.jsonl")

    total = len(lang_samples) + len(spoof_samples) + len(quality_samples) + len(ep_samples)
    print(f"Generated {total} dev clips in {OUT}")


if __name__ == "__main__":
    main()
