"""Demo: wav in -> AudioProfile JSON out.

    python scripts/run_inference.py path/to/audio.wav
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audioprofile.inference import AudioProfiler  # noqa: E402


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    profiler = AudioProfiler()
    profile = profiler.profile(sys.argv[1])
    print(profile.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
