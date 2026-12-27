import numpy as np
import pytest
import torch

from wam.device import probe
from wam.vision import BlockEncoder, Frames, splits


def test_device_check(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert probe()["device"] == "cpu"
    with pytest.raises(RuntimeError, match="CUDA required"):
        probe(require_cuda=True)


def test_encoder_forward_only(tmp_path):
    np.savez(tmp_path / "demo.npz", valid=True, seed=2, kind="clean",
             rgb=np.full((2, 64, 64, 3), 255, dtype=np.uint8),
             block=np.array([[1.25, .65, .42], [1.29, .66, .42]]))
    frames = Frames(tmp_path)
    rgb, target = frames[0]
    assert rgb.shape == (3, 64, 64) and rgb.min() == 1
    torch.testing.assert_close(target, torch.tensor([1.25, .65]))
    with torch.inference_mode():
        model = BlockEncoder()
        assert sum(p.numel() for p in model.parameters()) == 145602
        assert model(rgb.unsqueeze(0)).shape == (1, 2)
    with pytest.raises(ValueError, match="seed shared"):
        splits(tmp_path, tmp_path)


def test_reject_test_conditions(tmp_path):
    np.savez(tmp_path / "shift.npz", valid=True, kind="shift")
    with pytest.raises(ValueError, match="Evaluation condition"):
        Frames(tmp_path)
