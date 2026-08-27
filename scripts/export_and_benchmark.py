"""ONNX export, PyTorch≈ONNX validation, then the full benchmark suite:

1. shared one-pass vs N specialist encoder passes (PyTorch)
2. PyTorch vs ONNX Runtime latency, several durations
Writes reports/benchmarks/*.json. INT8 quantization is a Stage-2 experiment
(see TODO.md) and will reuse this same harness.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audioprofile.benchmark import (  # noqa: E402
    benchmark_callable, benchmark_shared_vs_specialists, platform_info, save_report,
)
from audioprofile.config import load_config  # noqa: E402
from audioprofile.export_onnx import ExportWrapper, export, onnx_logits  # noqa: E402
from audioprofile.models.multitask import MultiTaskModel  # noqa: E402


def main(config="configs/base.yaml"):
    cfg = load_config(ROOT / config)
    model = MultiTaskModel(cfg)
    heads_path = ROOT / cfg.paths.models / "heads.pt"
    if heads_path.exists():
        model.load_heads(heads_path)
    model.eval()
    sr = cfg.backbone.sample_rate
    bench_dir = ROOT / cfg.paths.reports / "benchmarks"

    # --- 1. the core deployment comparison ---
    rng = np.random.default_rng(0)
    audio3s = rng.standard_normal(sr * 3).astype(np.float32) * 0.1
    print("Benchmarking shared vs specialists (3 s audio)...")
    core = benchmark_shared_vs_specialists(model, audio3s, sr, warmup=2, runs=12)
    core["platform"] = platform_info()
    save_report(core, bench_dir / "shared_vs_specialists.json")
    print(f"  shared p50={core['shared_one_pass']['p50_ms']:.0f}ms  "
          f"specialists p50={core['specialists']['p50_ms']:.0f}ms  "
          f"speedup={core['speedup_p50']:.2f}x")

    # --- 2. ONNX export + validation ---
    onnx_path = ROOT / cfg.paths.models / "audioprofile.onnx"
    print("Exporting ONNX...")
    tasks = export(model, onnx_path, sr)

    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    wrapper = ExportWrapper(model).eval()
    with torch.no_grad():
        torch_out = wrapper(torch.from_numpy(audio3s).unsqueeze(0))
    ort_out = onnx_logits(sess, audio3s)
    max_diff = max(
        float(np.abs(t.numpy() - o).max()) for t, o in zip(torch_out, ort_out)
    )
    print(f"  PyTorch vs ONNX max |diff| = {max_diff:.2e}")
    assert max_diff < 1e-3, "ONNX output does not match PyTorch — do not benchmark it"

    # --- 3. PyTorch vs ONNX latency across durations ---
    runtime_report = {"platform": platform_info(), "tasks": tasks,
                      "onnx_max_abs_diff": max_diff, "durations": {}}
    for dur in [1, 3, 5]:
        audio = rng.standard_normal(sr * dur).astype(np.float32) * 0.1
        pt = benchmark_callable(lambda: model(audio), dur, warmup=2, runs=10)
        ox = benchmark_callable(lambda: onnx_logits(sess, audio), dur, warmup=2, runs=10)
        runtime_report["durations"][f"{dur}s"] = {"pytorch_fp32": pt, "onnx_fp32": ox}
        print(f"  {dur:>2}s audio: pytorch p50={pt['p50_ms']:.0f}ms  "
              f"onnx p50={ox['p50_ms']:.0f}ms")
    onnx_size_mb = onnx_path.stat().st_size / 1e6
    runtime_report["onnx_model_size_mb"] = onnx_size_mb
    save_report(runtime_report, bench_dir / "runtime_comparison.json")
    print(f"ONNX model size: {onnx_size_mb:.0f} MB")
    print("Saved reports/benchmarks/*.json")


if __name__ == "__main__":
    main()
