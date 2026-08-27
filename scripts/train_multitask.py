"""Joint multi-task training + negative-transfer comparison.

Trains all four heads together (task-specific batches, configurable sampling),
evaluates each task, and writes the single-task vs multi-task comparison that
answers RQ3/RQ4. Saves the deployable heads to models/heads.pt.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audioprofile.config import load_config  # noqa: E402
from audioprofile.models.heads import build_heads  # noqa: E402
from audioprofile.training.trainer import (  # noqa: E402
    evaluate_task, load_task_arrays, save_metrics, set_seed, train_multitask,
)


def main(config="configs/base.yaml"):
    cfg = load_config(ROOT / config)
    set_seed(cfg.training.seed)
    heads = build_heads(cfg)

    data, val = {}, {}
    for task, tcfg in cfg.tasks.items():
        layer = tcfg["layer"]
        data[task] = load_task_arrays(cfg, task, "train", layer)
        val[task] = load_task_arrays(cfg, task, "val", layer)

    history = train_multitask(heads, cfg, data)

    results = {}
    for task, tcfg in cfg.tasks.items():
        X_va, y_va = val[task]
        m = evaluate_task(heads[task], task, tcfg["type"], X_va, y_va, len(tcfg["labels"]))
        results[task] = {"layer": tcfg["layer"], **m}
        print(f"[multitask/{task}] {m}")

    out_dir = ROOT / cfg.paths.reports / "metrics"
    save_metrics(results, out_dir / "multi_task.json")
    save_metrics(history, out_dir / "multi_task_loss_history.json")

    single_path = out_dir / "single_task.json"
    if single_path.exists():
        single = json.loads(single_path.read_text())
        comparison = {
            task: {
                "single_task_macro_f1": single[task].get("macro_f1"),
                "multi_task_macro_f1": results[task].get("macro_f1"),
                "delta": (results[task].get("macro_f1", 0) or 0)
                         - (single[task].get("macro_f1", 0) or 0),
            }
            for task in results
        }
        save_metrics(comparison, out_dir / "negative_transfer.json")
        print("Negative-transfer comparison:")
        for t, c in comparison.items():
            print(f"  {t}: single={c['single_task_macro_f1']:.3f} "
                  f"multi={c['multi_task_macro_f1']:.3f} delta={c['delta']:+.3f}")

    models_dir = ROOT / cfg.paths.models
    models_dir.mkdir(parents=True, exist_ok=True)
    import torch
    torch.save(heads.state_dict(), models_dir / "heads.pt")
    print(f"Saved deployable heads -> {models_dir / 'heads.pt'}")


if __name__ == "__main__":
    main()
