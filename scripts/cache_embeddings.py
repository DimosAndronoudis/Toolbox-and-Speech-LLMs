"""Run the frozen encoder ONCE over each manifest and cache pooled embeddings.

Only pooled vectors per probe layer are stored (768 floats each), not full
temporal sequences — this is what keeps the disk budget tiny.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audioprofile.config import load_config  # noqa: E402
from audioprofile.data.manifest import read_manifest  # noqa: E402
from audioprofile.models.backbone import FrozenBackbone  # noqa: E402
from audioprofile.preprocessing import load_audio  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--tasks", nargs="*", default=None,
                    help="tasks to cache (default: all in config)")
    args = ap.parse_args()

    cfg = load_config(ROOT / args.config)
    layers = cfg.backbone.probe_layers
    backbone = FrozenBackbone(cfg.backbone.name, cfg.backbone.sample_rate)
    cache_dir = ROOT / cfg.paths.cache
    cache_dir.mkdir(parents=True, exist_ok=True)

    tasks = args.tasks or list(cfg.tasks.keys())
    for task in tasks:
        manifest = ROOT / cfg.paths.manifests / f"{task}.jsonl"
        if not manifest.exists():
            print(f"[skip] no manifest for {task}")
            continue
        samples = read_manifest(manifest)
        start = time.perf_counter()
        ids, per_layer = [], {l: [] for l in layers}
        for i, s in enumerate(samples):
            audio = load_audio(ROOT / s.audio, cfg.backbone.sample_rate,
                               cfg.backbone.max_duration_s)
            pooled = backbone.pooled_layers(audio, layers, cfg.pooling.method)
            ids.append(s.sample_id)
            for l in layers:
                per_layer[l].append(pooled[l])
            if (i + 1) % 25 == 0:
                print(f"  {task}: {i + 1}/{len(samples)}")
        out = cache_dir / f"{task}.npz"
        np.savez(out, sample_ids=np.array(ids),
                 **{f"layer_{l}": np.stack(per_layer[l]).astype(np.float32) for l in layers})
        print(f"[done] {task}: {len(ids)} samples -> {out} "
              f"({time.perf_counter() - start:.1f}s)")


if __name__ == "__main__":
    main()
