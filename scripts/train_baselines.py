"""Single-task baselines: one fresh head per task on cached embeddings.

These numbers are the reference against which multi-task training is judged
(negative-transfer analysis needs them).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audioprofile.config import load_config  # noqa: E402
from audioprofile.models.heads import TaskHead  # noqa: E402
from audioprofile.models.pooling import pooled_dim  # noqa: E402
from audioprofile.training.trainer import (  # noqa: E402
    evaluate_task, load_task_arrays, save_metrics, set_seed, train_head,
)


def main(config="configs/base.yaml"):
    cfg = load_config(ROOT / config)
    set_seed(cfg.training.seed)
    input_dim = pooled_dim(cfg.backbone.hidden_size, cfg.pooling.method)

    results = {}
    for task, tcfg in cfg.tasks.items():
        layer = tcfg["layer"]
        X_tr, y_tr = load_task_arrays(cfg, task, "train", layer)
        X_va, y_va = load_task_arrays(cfg, task, "val", layer)
        head = TaskHead(input_dim, len(tcfg["labels"]),
                        cfg.heads.hidden_dim, cfg.heads.dropout)
        train_head(head, tcfg["type"], X_tr, y_tr, cfg)
        m = evaluate_task(head, task, tcfg["type"], X_va, y_va, len(tcfg["labels"]))
        results[task] = {"layer": layer, "n_train": len(X_tr), "n_val": len(X_va), **m}
        print(f"[{task}] layer={layer} {m}")

    save_metrics(results, ROOT / cfg.paths.reports / "metrics" / "single_task.json")
    print("Saved reports/metrics/single_task.json")


if __name__ == "__main__":
    main()
