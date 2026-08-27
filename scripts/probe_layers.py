"""Layer probing: identical head, different encoder layers, every task.

Answers RQ2 (which layers carry which information) and updates nothing by
itself — configs/base.yaml is edited by hand once the table is inspected.
"""
from __future__ import annotations

import csv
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

PRIMARY = {"multiclass": "macro_f1", "multilabel": "macro_f1"}


def main(config="configs/base.yaml"):
    cfg = load_config(ROOT / config)
    input_dim = pooled_dim(cfg.backbone.hidden_size, cfg.pooling.method)
    layers = cfg.backbone.probe_layers

    table, detail = {}, {}
    for task, tcfg in cfg.tasks.items():
        row = {}
        for layer in layers:
            set_seed(cfg.training.seed)  # same init for a fair comparison
            X_tr, y_tr = load_task_arrays(cfg, task, "train", layer)
            X_va, y_va = load_task_arrays(cfg, task, "val", layer)
            head = TaskHead(input_dim, len(tcfg["labels"]),
                            cfg.heads.hidden_dim, cfg.heads.dropout)
            train_head(head, tcfg["type"], X_tr, y_tr, cfg)
            m = evaluate_task(head, task, tcfg["type"], X_va, y_va, len(tcfg["labels"]))
            row[layer] = m[PRIMARY[tcfg["type"]]]
            detail[f"{task}_layer{layer}"] = m
            print(f"[{task}] layer {layer}: {PRIMARY[tcfg['type']]}={row[layer]:.3f}")
        best = max(row, key=row.get)
        table[task] = {**{f"L{l}": row[l] for l in layers}, "best_layer": best}
        print(f"[{task}] best layer: {best}")

    out_dir = ROOT / cfg.paths.reports / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "layer_probing.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["task"] + [f"L{l}" for l in layers] + ["best_layer"])
        for task, row in table.items():
            writer.writerow([task] + [f"{row[f'L{l}']:.4f}" for l in layers]
                            + [row["best_layer"]])
    save_metrics(detail, out_dir / "layer_probing_detail.json")
    print("Saved reports/metrics/layer_probing.csv")


if __name__ == "__main__":
    main()
