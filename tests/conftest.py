import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from audioprofile.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config(ROOT / "configs" / "base.yaml")


@pytest.fixture(scope="session")
def backbone(cfg):
    from audioprofile.models.backbone import FrozenBackbone

    return FrozenBackbone(cfg.backbone.name, cfg.backbone.sample_rate)


@pytest.fixture()
def audio_1s(cfg):
    rng = np.random.default_rng(0)
    return (rng.standard_normal(cfg.backbone.sample_rate) * 0.1).astype(np.float32)
