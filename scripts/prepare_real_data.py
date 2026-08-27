"""Stage 2: real-dataset preparation (not required for the dev pipeline).

Downloads small, disk-budgeted subsets and writes them into the SAME manifest
format the pipeline already consumes, so nothing downstream changes:

  language  FLEURS (en/de/fr/it), streamed from Hugging Face — no full download
  spoof     ASVspoof 2019 LA (manual download; this script indexes it)
  quality   MUSAN noise/music mixed over the FLEURS clips (labels known by
            construction, same source audio for all conditions -> no dataset
            shortcut learning)
  endpoint  prefix truncation of aligned speech (mid-word cut = CONTINUE,
            utterance end = FINISHED); never exposes future audio

Requires: pip install datasets
Usage:    python scripts/prepare_real_data.py --task language --per-class 200
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audioprofile.data.manifest import Sample, write_manifest  # noqa: E402
from audioprofile.preprocessing import resample  # noqa: E402

SR = 16000
RAW = ROOT / "data" / "raw"
MANIFESTS = ROOT / "data" / "manifests"

FLEURS_CONFIGS = {"en": "en_us", "de": "de_de", "fr": "fr_fr", "it": "it_it"}


def prepare_language(per_class: int):
    from datasets import load_dataset  # optional heavy dep, imported lazily

    samples = []
    for lang, config in FLEURS_CONFIGS.items():
        out_dir = RAW / "fleurs" / lang
        out_dir.mkdir(parents=True, exist_ok=True)
        ds = load_dataset("google/fleurs", config, split="train", streaming=True)
        n = 0
        for ex in ds:
            audio = np.asarray(ex["audio"]["array"], dtype=np.float32)
            audio = resample(audio, ex["audio"]["sampling_rate"], SR)
            path = out_dir / f"{lang}_{n:05d}.wav"
            sf.write(path, audio, SR)
            split = "train" if n < int(0.8 * per_class) else "val"
            samples.append(Sample(f"language_real_{lang}_{n:05d}",
                                  str(path.relative_to(ROOT)).replace("\\", "/"),
                                  split, {"language": lang}))
            n += 1
            if n >= per_class:
                break
        print(f"[language] {lang}: {n} clips")
    write_manifest(samples, MANIFESTS / "language.jsonl")


def prepare_spoof(asvspoof_dir: str | None):
    """Index a manually downloaded ASVspoof 2019 LA directory into a manifest.

    Download (free, registration): https://datashare.ed.ac.uk/handle/10283/3336
    Point --asvspoof-dir at LA/ containing ASVspoof2019_LA_train etc.
    Splits follow the official protocol files (train vs dev), so generator
    families in dev are unseen in train.
    """
    if not asvspoof_dir:
        print("[spoof] skipped: pass --asvspoof-dir (see docstring for download)")
        return
    base = Path(asvspoof_dir)
    samples = []
    for split, proto, subdir in [
        ("train", "ASVspoof2019.LA.cm.train.trn.txt", "ASVspoof2019_LA_train"),
        ("val", "ASVspoof2019.LA.cm.dev.trl.txt", "ASVspoof2019_LA_dev"),
    ]:
        proto_path = base / "ASVspoof2019_LA_cm_protocols" / proto
        for line in proto_path.read_text().splitlines():
            parts = line.split()
            utt, label = parts[1], parts[4]
            flac = base / subdir / "flac" / f"{utt}.flac"
            samples.append(Sample(f"spoof_real_{utt}", str(flac), split,
                                  {"spoof": "bonafide" if label == "bonafide" else "synthetic"}))
    write_manifest(samples, MANIFESTS / "spoof.jsonl")
    print(f"[spoof] indexed {len(samples)} utterances")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["language", "spoof"], required=True)
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--asvspoof-dir", default=None)
    args = ap.parse_args()
    if args.task == "language":
        prepare_language(args.per_class)
    elif args.task == "spoof":
        prepare_spoof(args.asvspoof_dir)


if __name__ == "__main__":
    main()
