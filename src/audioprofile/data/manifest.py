"""JSONL manifests with partial-label support.

Real datasets do not carry every AudioProfile annotation, so any label may be
missing (None). Losses are only computed where labels exist.

Record format:
    {"sample_id": "...", "audio": "path.wav", "split": "train",
     "labels": {"language": "en"}}          # other tasks simply absent
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


@dataclass
class Sample:
    sample_id: str
    audio: str
    split: str = "train"
    labels: dict[str, Any] = field(default_factory=dict)

    def label(self, task: str) -> Any | None:
        return self.labels.get(task)


def read_manifest(path: str | Path) -> list[Sample]:
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(Sample(**json.loads(line)))
    return samples


def write_manifest(samples: Iterator[Sample] | list[Sample], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s.__dict__, ensure_ascii=False) + "\n")
