import numpy as np
import pytest
import torch

from audioprofile.models.heads import TaskHead, build_heads
from audioprofile.models.pooling import mean_pool, mean_std_pool, pool, pooled_dim
from audioprofile.training.losses import task_loss


def test_pooling_shapes():
    x = torch.randn(2, 50, 768)
    assert mean_pool(x).shape == (2, 768)
    assert mean_std_pool(x).shape == (2, 1536)
    with pytest.raises(ValueError):
        pool(x, "nope")
    assert pooled_dim(768, "mean_std") == 1536


def test_task_head_output_shape():
    head = TaskHead(768, 4)
    out = head(torch.randn(5, 768))
    assert out.shape == (5, 4)


def test_build_heads_matches_config(cfg):
    heads = build_heads(cfg)
    assert set(heads.keys()) == set(cfg.tasks.keys())
    x = torch.randn(3, pooled_dim(cfg.backbone.hidden_size, cfg.pooling.method))
    for task, tcfg in cfg.tasks.items():
        assert heads[task](x).shape == (3, len(tcfg["labels"]))


def test_losses():
    logits = torch.randn(4, 3)
    assert task_loss("multiclass", logits, torch.tensor([0, 1, 2, 0])).ndim == 0
    ml_logits = torch.randn(4, 4)
    targets = torch.randint(0, 2, (4, 4))
    assert task_loss("multilabel", ml_logits, targets).ndim == 0
    with pytest.raises(ValueError):
        task_loss("regression", logits, torch.zeros(4))


def test_missing_labels_do_not_crash(cfg, tmp_path):
    """A manifest where most samples lack the task label must still train."""
    from audioprofile.data.manifest import Sample, write_manifest
    from audioprofile.training.trainer import load_task_arrays

    n, h = 10, cfg.backbone.hidden_size
    ids = [f"s{i}" for i in range(n)]
    samples = [
        Sample(ids[i], "x.wav", "train",
               {"language": "en" if i % 2 == 0 else None} if i < 6 else {})
        for i in range(n)
    ]
    # drop explicit None to mimic absent keys too
    for s in samples:
        s.labels = {k: v for k, v in s.labels.items() if v is not None}
    manifests = tmp_path / "manifests"
    cache = tmp_path / "cache"
    cache.mkdir()
    write_manifest(samples, manifests / "language.jsonl")
    np.savez(cache / "language.npz", sample_ids=np.array(ids),
             **{f"layer_{l}": np.random.randn(n, h).astype(np.float32)
                for l in cfg.backbone.probe_layers})

    cfg2 = dict(cfg)
    cfg2["paths"] = dict(cfg["paths"], manifests=str(manifests), cache=str(cache))
    from audioprofile.config import Config

    X, y = load_task_arrays(Config(cfg2), "language", "train", 9)
    assert len(X) == 3  # only the labeled samples
    assert (y == 0).all()
