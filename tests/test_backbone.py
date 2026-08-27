import numpy as np
import torch


def test_backbone_is_frozen(backbone):
    assert not any(p.requires_grad for p in backbone.model.parameters())
    assert not backbone.model.training


def test_hidden_states_shapes(backbone, audio_1s):
    hs = backbone.hidden_states(audio_1s)
    # embedding output + 12 transformer layers
    assert len(hs) == backbone.num_layers + 1
    for h in hs:
        assert h.ndim == 3 and h.shape[0] == 1 and h.shape[2] == backbone.hidden_size


def test_layer_selection_differs(backbone, audio_1s):
    hs = backbone.hidden_states(audio_1s)
    assert not torch.allclose(hs[3], hs[12])


def test_pooled_layers_returns_requested(backbone, audio_1s, cfg):
    pooled = backbone.pooled_layers(audio_1s, cfg.backbone.probe_layers, "mean")
    assert set(pooled.keys()) == set(cfg.backbone.probe_layers)
    for v in pooled.values():
        assert v.shape == (backbone.hidden_size,)
        assert v.dtype == np.float32
