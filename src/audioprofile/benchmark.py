"""Latency benchmark harness.

Warmup + many measured runs; reports p50/p90/p95/p99, mean, RTF, model size.
Includes the project's central comparison: N specialist encoder passes vs ONE
shared pass over the same heads.
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np


def _run_timed(fn, warmup: int, runs: int) -> np.ndarray:
    for _ in range(warmup):
        fn()
    times = np.empty(runs)
    for i in range(runs):
        start = time.perf_counter()
        fn()
        times[i] = time.perf_counter() - start
    return times * 1000  # ms


def summarize(times_ms: np.ndarray, audio_duration_s: float) -> dict:
    return {
        "p50_ms": float(np.percentile(times_ms, 50)),
        "p90_ms": float(np.percentile(times_ms, 90)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "p99_ms": float(np.percentile(times_ms, 99)),
        "mean_ms": float(times_ms.mean()),
        "rtf": float(times_ms.mean() / 1000 / audio_duration_s),
        "runs": len(times_ms),
    }


def benchmark_callable(fn, audio_duration_s: float, warmup: int = 5, runs: int = 30) -> dict:
    return summarize(_run_timed(fn, warmup, runs), audio_duration_s)


def benchmark_shared_vs_specialists(model, audio: np.ndarray, sample_rate: int = 16000,
                                    warmup: int = 3, runs: int = 20) -> dict:
    """The core deployment question: how much does sharing the encoder save?"""
    duration = len(audio) / sample_rate
    tasks = list(model.heads.keys())

    shared = benchmark_callable(lambda: model(audio), duration, warmup, runs)

    def specialists():
        for t in tasks:
            model.forward_specialist(audio, t)

    independent = benchmark_callable(specialists, duration, warmup, runs)
    return {
        "audio_duration_s": duration,
        "tasks": tasks,
        "shared_one_pass": {**shared, "encoder_passes": 1},
        "specialists": {**independent, "encoder_passes": len(tasks)},
        "speedup_p50": independent["p50_ms"] / shared["p50_ms"],
    }


def platform_info() -> dict:
    return {
        "machine": platform.machine(),
        "processor": platform.processor(),
        "system": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }


def save_report(report: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
