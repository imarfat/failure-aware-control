from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wam.config import load
from wam.disturbances import Event
from wam.dynamics import ForwardModel, H, ensemble, rollout_loss, windows
from wam.dynamics_trials import branch, verify_files
from wam.evaluate_dynamics import association, masks, measurements, ranks
from wam.policy import fingerprint
from wam.simulator import Fetch
from wam.train_dynamics import bootstrap


def test_window_indices_edit_and_episode_boundary():
    q = torch.arange(13.).reshape(-1, 1).repeat(1, 5)
    q[4:] += 100
    a = torch.arange(12.).reshape(-1, 1).repeat(1, 3)
    z, commands, targets, valid = windows(q, a, cut=4)
    assert valid.sum(1).tolist() == [3, 2, 1, 8, 7, 6, 5, 4, 3, 2, 1]
    assert z[:, 5].tolist() == [0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1]
    assert commands[:, 0, 0].tolist() == [0, 1, 2, *range(4, 12)]
    assert targets[3, :, 0].tolist() == list(range(105, 113))
    assert not (targets[valid] == 104).any()
    assert not (commands[valid] == 3).any()
    with pytest.raises(ValueError):
        windows(q[:-1], a)


def test_rollout_is_causal_and_differentiable():
    model = ForwardModel()
    assert sum(p.numel() for p in model.parameters()) == 5381
    # Construct delta_x = action_x + previous delta_x for positive inputs.
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.net[0].weight[0, [5, 10]] = 1
        model.net[2].weight[0, 0] = model.net[4].weight[0, 0] = 1
    a = torch.ones(1, H, 3, requires_grad=True)
    path = model(torch.zeros(1, 10), a)
    assert path[0, :, 0].tolist() == [1, 3, 6, 10, 15, 21, 28, 36]
    path[0, -1, 0].backward()
    assert a.grad[0, :, 0].tolist() == list(range(H, 0, -1))


def test_equal_window_weight_and_masked_gradient():
    pred = torch.tensor([[1., 99.], [2., 2.]], requires_grad=True)
    path = pred[..., None].expand(-1, -1, 5)
    mask = torch.tensor([[True, False], [True, True]])
    loss = rollout_loss(path, torch.zeros_like(path), mask, torch.ones(5))
    assert loss.item() == pytest.approx(2.5)
    loss.backward()
    assert pred.grad[0, 1] == 0


def test_whole_episode_bootstrap_with_replacement():
    ids, chosen = bootstrap([2, 3, 4, 5], 101)
    episodes = [[0, 1], [2, 3, 4], list(range(5, 9)), list(range(9, 14))]
    assert ids.tolist() == [j for i in chosen for j in episodes[i]]
    assert len(set(chosen)) < len(chosen)
    assert torch.equal(ids, bootstrap([2, 3, 4, 5], 101)[0])


def test_planar_sample_disagreement():
    def predictor(offset):
        return lambda z, a: torch.tensor([[[offset * 3., offset * 4., 99. * offset, 0., 0.]]])
    mean, u, members = ensemble([predictor(i) for i in [-1, 0, 1]], None, None)
    assert members.shape == (3, 1, 1, 5)
    assert torch.count_nonzero(mean) == 0
    assert u.item() == 5


def test_matched_controls_use_seed_and_plan_origin():
    d = dict(kind=np.array(["clean", "clean", "shift", "clean", "loss"]),
             seed=np.array([1, 1, 1, 2, 2]), start=np.array([8, 16, 16, 16, 16]),
             contact=np.array([[False], [True], [True], [False], [False]]))
    m = masks(d)
    assert np.flatnonzero(m["shift_control"]).tolist() == [1]
    assert np.flatnonzero(m["loss_control"]).tolist() == [3]
    assert np.flatnonzero(m["contact"]).tolist() == [1]
    assert np.flatnonzero(m["free"]).tolist() == [0, 3]


def test_visual_stationary_baseline_and_physical_scoring():
    forecast = np.zeros((1, 1, 5))
    d = dict(forecast=forecast, oracle=forecast, state=np.zeros((1, 10)),
             observed=forecast, physical=np.array([[[.003, .004]]]), spread=np.zeros((1, 1)))
    d["state"][0, 0] = .003
    scores = measurements(d)
    assert scores["physical"].item() == pytest.approx(5.)
    assert scores["stationary"].item() == pytest.approx(4.)
    assert scores["encoded"].item() == 0


def test_disagreement_ranks_handle_ties():
    x = np.array([4., 1., 1., 0.])
    assert ranks(x).tolist() == [4., 2.5, 2.5, 1.]
    assert association(x, -x)["rho"] == pytest.approx(-1)
    assert association(x, x * 0)["rho"] is None


def test_reject_changed_frozen_weights(tmp_path):
    cfg = {}
    for key in ("encoder", "policy"):
        path = tmp_path / key
        path.write_bytes(b"frozen")
        cfg[key], cfg[key + "_sha256"] = path, fingerprint(path)
    verify_files(cfg)
    cfg["encoder"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="encoder"):
        verify_files(cfg)


def test_replayed_disturbances_share_the_plan_prefix():
    cfg = load()
    start, k = 16, 18
    schedule = dict(cfg["disturbance"], first=k, last=k)
    actions = np.tile(np.array([0., 0., .05], dtype=np.float32), (start + H, 1))
    ctl = SimpleNamespace(encoder=lambda rgb: torch.zeros(len(rgb), 2), device="cpu")
    with Fetch(cfg["task"]) as env:
        direction = env.reset(0)
        block, grip = [env.block[:2]], [env.grip]
        for a in actions:
            env.step(a)
            block.append(env.block[:2])
            grip.append(env.grip)
        outcomes = {}
        for kind in ("loss", "shift"):
            event = Event.sample(schedule, kind, 0, direction)
            outcomes[kind] = branch(env, ctl, 0, start, event, actions, block, grip)

    clean = np.stack(block[start + 1:])
    loss, shift = outcomes["loss"], outcomes["shift"]
    np.testing.assert_array_equal(loss["physical"][:2], clean[:2])
    expected = actions[start:].copy()
    expected[2:5] = 0
    np.testing.assert_array_equal(loss["applied"], expected)
    np.testing.assert_array_equal(shift["applied"], actions[start:])
    np.testing.assert_array_equal(shift["physical"][0], clean[0])
    assert np.linalg.norm(shift["physical"][1] - clean[1]) == pytest.approx(.04)
