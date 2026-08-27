"""Training on cached pooled embeddings.

The expensive encoder runs once (scripts/cache_embeddings.py). Heads then train
in seconds on CPU, which is what makes hundreds of experiments viable on a
laptop. Caching is a development optimization only — production inference is
always audio -> encoder -> heads.

Cache layout (one .npz per manifest):
    data/cached/<manifest_stem>.npz
        sample_ids: [N] str
        layer_<l>:  [N, H] float32 for each cached layer
Labels stay in the manifest; arrays are aligned by sample_ids order.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..data.manifest import read_manifest
from .losses import task_loss
from .metrics import accuracy, eer, false_cutoff_rate, macro_f1, multilabel_f1


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_task_arrays(cfg, task: str, split: str, layer: int):
    """Return (X [N,D], y) for one task/split from the cache + manifest."""
    manifest_path = Path(cfg.paths.manifests) / f"{task}.jsonl"
    cache_path = Path(cfg.paths.cache) / f"{task}.npz"
    samples = {s.sample_id: s for s in read_manifest(manifest_path)}
    data = np.load(cache_path, allow_pickle=False)
    sample_ids = [str(s) for s in data["sample_ids"]]
    X_all = data[f"layer_{layer}"]

    tcfg = cfg.tasks[task]
    labels = tcfg["labels"]
    label_to_idx = {l: i for i, l in enumerate(labels)}

    xs, ys = [], []
    for i, sid in enumerate(sample_ids):
        s = samples.get(sid)
        if s is None or s.split != split:
            continue
        y = s.label(task)
        if y is None:
            continue
        if tcfg["type"] == "multilabel":
            ys.append([float(y.get(l, 0)) for l in labels])
        else:
            ys.append(label_to_idx[y])
        xs.append(X_all[i])
    X = np.stack(xs).astype(np.float32)
    y = np.asarray(ys, dtype=np.float32 if tcfg["type"] == "multilabel" else np.int64)
    return X, y


def _batches(n: int, batch_size: int, shuffle: bool = True):
    idx = np.random.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, batch_size):
        yield idx[i : i + batch_size]


def train_head(head: nn.Module, task_type: str, X: np.ndarray, y: np.ndarray, cfg) -> nn.Module:
    """Train one head on cached embeddings."""
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.training.lr,
                            weight_decay=cfg.training.weight_decay)
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y)
    head.train()
    for _ in range(cfg.training.epochs):
        for b in _batches(len(Xt), cfg.training.batch_size):
            opt.zero_grad()
            loss = task_loss(task_type, head(Xt[b]), yt[b])
            loss.backward()
            opt.step()
    head.eval()
    return head


def evaluate_task(head: nn.Module, task: str, task_type: str,
                  X: np.ndarray, y: np.ndarray, n_classes: int) -> dict:
    head.eval()
    with torch.inference_mode():
        logits = head(torch.from_numpy(X))
    if task_type == "multilabel":
        probs = torch.sigmoid(logits).numpy()
        m = multilabel_f1(y.astype(int), probs)
    else:
        probs = torch.softmax(logits, dim=-1).numpy()
        y_pred = probs.argmax(axis=1)
        y_int = y.astype(int)
        m = {
            "accuracy": accuracy(y_int, y_pred),
            "macro_f1": macro_f1(y_int, y_pred, n_classes),
        }
        if n_classes == 2:
            m["eer"] = eer((y_int == 1).astype(int), probs[:, 1])
        if task == "endpoint":
            m["false_cutoff_rate"] = false_cutoff_rate(y_int, y_pred, continue_idx=1)
    return m


def train_multitask(model_heads: nn.ModuleDict, cfg, data: dict[str, tuple]) -> dict:
    """Joint training with task-specific batches.

    data: {task: (X_train, y_train)} — each task uses embeddings from its own
    configured layer, exactly as the shared model will read them at inference.
    Each optimization step draws ONE task (configurable sampling probabilities)
    and updates only that head, which implements masked losses without
    collation complexity.
    """
    opt = torch.optim.AdamW(model_heads.parameters(), lr=cfg.training.lr,
                            weight_decay=cfg.training.weight_decay)
    tasks = list(data.keys())
    probs = np.array([cfg.training.task_sampling[t] for t in tasks], dtype=float)
    probs = probs / probs.sum()
    tensors = {t: (torch.from_numpy(X), torch.from_numpy(y)) for t, (X, y) in data.items()}

    steps_per_epoch = max(
        1, sum(len(X) for X, _ in tensors.values()) // cfg.training.batch_size
    )
    history = {t: [] for t in tasks}
    for _ in range(cfg.training.epochs):
        epoch_losses = {t: [] for t in tasks}
        for _ in range(steps_per_epoch):
            task = np.random.choice(tasks, p=probs)
            X, y = tensors[task]
            b = np.random.choice(len(X), size=min(cfg.training.batch_size, len(X)),
                                 replace=False)
            opt.zero_grad()
            loss = task_loss(cfg.tasks[task]["type"], model_heads[task](X[b]), y[b])
            loss.backward()
            opt.step()
            epoch_losses[task].append(loss.item())
        # never track only total loss: log every task separately
        for t in tasks:
            history[t].append(float(np.mean(epoch_losses[t])) if epoch_losses[t] else None)
    model_heads.eval()
    return history


def save_metrics(metrics: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
