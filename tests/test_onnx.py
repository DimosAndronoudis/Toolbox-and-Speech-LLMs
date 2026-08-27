import numpy as np
import pytest
import torch


@pytest.mark.slow
def test_onnx_matches_pytorch(cfg, backbone, tmp_path):
    from audioprofile.export_onnx import ExportWrapper, export, onnx_logits
    from audioprofile.models.multitask import MultiTaskModel

    model = MultiTaskModel(cfg, backbone=backbone)
    path = tmp_path / "model.onnx"
    export(model, path, cfg.backbone.sample_rate)

    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1)
    wrapper = ExportWrapper(model).eval()
    for dur in [1, 2]:  # dynamic axis must work for several lengths
        audio = (rng.standard_normal(cfg.backbone.sample_rate * dur) * 0.1).astype(np.float32)
        with torch.inference_mode():
            torch_out = wrapper(torch.from_numpy(audio).unsqueeze(0))
        ort_out = onnx_logits(sess, audio)
        for t, o in zip(torch_out, ort_out):
            assert np.allclose(t.numpy(), o, atol=1e-3), "PyTorch/ONNX mismatch"
