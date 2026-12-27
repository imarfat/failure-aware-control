import numpy as np
import pytest
import torch

from wam.evaluate_policy import aggregate
from wam.policy import Controller, Policy, features, imitation, targets, frozen_encoder
from wam.vision import BlockEncoder


def test_window_mask_and_weighting():
    y = torch.arange(30).reshape(10, 3).float()
    actions, valid = targets(y, cut=4)
    assert valid.sum(1).tolist() == [4, 3, 2, 1, 6, 5, 4, 3, 2, 1]
    pred = actions.clone()
    pred[~valid] = 100
    assert imitation(pred, actions, valid) == 0
    pred[3, 0] += 1
    assert imitation(pred, actions, valid).item() == pytest.approx(.1)
    assert imitation(pred[:, :1], actions, valid).item() == pytest.approx(.1)


def test_relative_features_and_shapes():
    q = torch.tensor([2., 3., 1., 1., 5.])
    x = features(q, q, torch.tensor([4., 5.]))
    assert x.tolist() == [2, 2, -1, -2, 5, 0, 0, 0, 0, 0, 4, 5]
    for h, n in [(1, 18563), (8, 21272)]:
        model = Policy(h)
        assert sum(p.numel() for p in model.parameters()) == n
        assert model(x[None]).shape == (1, h, 3)
        assert model(x[None]).abs().max() <= 1


def test_encoder_read_only(tmp_path):
    p = tmp_path / "encoder.pt"
    torch.save({"model": BlockEncoder().state_dict()}, p)
    encoder = frozen_encoder(p, "cpu")
    assert not encoder.training and not any(p.requires_grad for p in encoder.parameters())


@pytest.mark.parametrize("stride,calls,encodes", [(1, 50, 50), (2, 25, 50), (4, 13, 25), (8, 7, 13)])
def test_controller_caches_only_adjacent_observations(stride, calls, encodes):
    model = Policy(8)
    inputs = []
    model.register_forward_pre_hook(lambda module, args: inputs.append(args[0].clone()))
    ctl = Controller(lambda x: x.new_zeros((1, 2)), model, stride)
    for t in range(50):
        cmd = ctl.act(t, np.zeros((64, 64, 3), np.uint8), np.array([t, 0, 0]), np.zeros(2))
        np.testing.assert_array_equal(cmd, ctl.queue[t % stride])
    assert (ctl.calls, ctl.encodes) == (calls, encodes)
    assert inputs[0][0, 7] == 0 and all(x[0, 7] == 1 for x in inputs[1:])
    ctl.reset()
    assert ctl.previous is None and ctl.queue is None


def test_matched_shift_exclusions():
    rows = [dict(seed=s, fit_seed=42, kind="shift", valid=(s == 1 or name == "BC"),
                 success=name == "BC", method=name, calls=1, encodes=1, final_mm=15,
                 discarded=0, timing=np.zeros((50, 4)), contact=False)
            for s in (1, 2) for name in ("BC", "Chunk-8")]
    stats = aggregate(rows, ["BC", "Chunk-8"], [42])
    assert stats["excluded_shift_seeds"] == [2]
    shift = stats["conditions"]["shift"]
    assert shift["BC"]["episodes"] == shift["Chunk-8"]["episodes"] == 1
    assert shift["Chunk-8"]["delta_vs_bc_pp"] == -100
