import numpy as np
import torch

from audioprofile.training.metrics import (
    eer, false_cutoff_rate, macro_f1, multilabel_f1,
)


def test_macro_f1_perfect():
    y = np.array([0, 1, 2, 0, 1, 2])
    assert macro_f1(y, y, 3) == 1.0


def test_eer_separable_is_zero():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert eer(y, scores) == 0.0


def test_multilabel_f1_keys():
    y = np.array([[1, 0], [0, 1]])
    m = multilabel_f1(y, y.astype(float))
    assert m["macro_f1"] == 1.0 and m["micro_f1"] == 1.0


def test_false_cutoff_rate():
    # true CONTINUE (idx 1) predicted FINISHED (idx 0) = false cutoff
    y_true = np.array([1, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 0])
    assert false_cutoff_rate(y_true, y_pred, continue_idx=1) == 1 / 3


def test_multitask_one_encoder_pass(cfg, backbone, audio_1s, monkeypatch):
    """The shared model must call the encoder exactly once per forward."""
    from audioprofile.models.multitask import MultiTaskModel

    model = MultiTaskModel(cfg, backbone=backbone)
    calls = {"n": 0}
    original = backbone.hidden_states

    def counting(audio):
        calls["n"] += 1
        return original(audio)

    monkeypatch.setattr(backbone, "hidden_states", counting)
    logits = model(audio_1s)
    assert calls["n"] == 1
    assert set(logits.keys()) == set(cfg.tasks.keys())
    for task, tcfg in cfg.tasks.items():
        assert logits[task].shape == (1, len(tcfg["labels"]))


def test_multitask_uses_configured_layers(cfg, backbone):
    from audioprofile.models.multitask import MultiTaskModel

    model = MultiTaskModel(cfg, backbone=backbone)
    for task, tcfg in cfg.tasks.items():
        assert model.task_layers[task] == tcfg["layer"]


def test_head_save_load_roundtrip(cfg, backbone, tmp_path):
    from audioprofile.models.multitask import MultiTaskModel

    model = MultiTaskModel(cfg, backbone=backbone)
    path = tmp_path / "heads.pt"
    model.save_heads(path)
    model2 = MultiTaskModel(cfg, backbone=backbone)
    model2.load_heads(path)
    p1 = dict(model.heads.named_parameters())
    for name, p2 in model2.heads.named_parameters():
        assert torch.equal(p1[name], p2)
