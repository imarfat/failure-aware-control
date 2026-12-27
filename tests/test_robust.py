import csv
from pathlib import Path
import tomllib

import numpy as np
import pytest
import torch

from wam.adaptive_setup import read
from wam.aggregate import synchronize
from wam.expert import Expert
from wam.robust_diagnosis import classify, held
from wam.robust_policy import Chunk, encode, frame, project
from wam.robust_trials import Control
from wam.train_robust import examples


def test_partitions_are_fresh():
    spec = tomllib.loads(Path("configs/robust.toml").read_text())
    cfg = read("docs/recovery-cpu/manifest.json")
    assert spec["train_start"] > cfg["experiment"]["test"]["start"]+99
    assert spec["validation"]["start"] >= spec["train_start"]+spec["episodes_per_round"]*spec["rounds"]
    assert spec["test"]["start"] >= spec["validation"]["start"] + spec["validation"]["count"]


def test_diagnostic_priority_and_horizon():
    assert classify(True, True, [False]*10, 4) == "perception-sensitive"
    assert classify(False, True, [False]*10, 4) == "insufficient time"
    assert classify(False, False, [False]*10, 4) == "incorrect approach"
    assert classify(False, False, [True]*5+[False]*5, 4) == "lost contact"
    assert classify(False, False, [True]*10, 4) == "ineffective correction"
    cfg = read("docs/recovery-cpu/manifest.json")
    task = cfg["simulation"]["task"]
    blocks = np.array([[1.3, .75, .425]]*51)
    goal = np.array([1.3, .75])
    assert held(blocks, goal, task)
    blocks[-5, 0] += .04
    assert not held(blocks, goal, task)
    blocks[-5, 0] -= .04
    blocks[10, 2] = .30
    assert not held(blocks, goal, task)


def test_alignment_round_trip_and_rotation_invariance():
    q = torch.tensor([.1, .2, .15, .16, .43])
    goal = torch.tensor([.12, .23])
    basis, _ = frame(q, goal)
    plan = torch.rand(8, 3) * .5
    torch.testing.assert_close(project(project(plan, basis), basis, True), plan)
    x, _ = encode(q, q, q, goal, "aligned")
    rot = torch.tensor([-.2, .1, -.16, .15, .43])
    xrot, _ = encode(rot, rot, rot, torch.tensor([-.23, .12]), "aligned")
    torch.testing.assert_close(x, xrot)
    assert torch.isfinite(Chunk("aligned").plan(q, q, q, q[:2])).all()


def test_expert_queries_never_form_false_chunks_across_learner_transitions():
    q = torch.rand(14, 5)
    y = torch.rand(14, 3)
    x, targets, mask = examples(q, torch.tensor([1., .8]), y, 5, "world")
    assert mask[:5].sum(1).tolist() == [1]*5
    assert mask[5:].sum(1).tolist() == [8,8,7,6,5,4,3,2,1]
    torch.testing.assert_close(targets[:, 0], y)
    assert x.shape == (14, 12)


def test_history_is_causal_and_uses_only_previous_frames():
    q = torch.rand(9, 5)
    goal = torch.tensor([1.4, .75])
    labels = torch.rand(9, 3)
    x, _, _ = examples(q, goal, labels, 4, "history")
    for t in range(9):
        expected, _ = encode(q[t], q[max(0,t-1)], q[max(0,t-4)], goal, "history")
        torch.testing.assert_close(x[t], expected)
    assert x.shape == (9,17)
    assert sum(p.numel() for p in Chunk("history").parameters()) == 21912
    assert sum(p.numel() for p in Chunk("aligned").parameters()) == 21272


def test_expert_synchronization_only_for_aligned_descents():
    expert = Expert()
    block, goal = np.array([1., 1., .42]), np.array([1.1, 1.])
    synchronize(expert, np.array([.95, 1.03, .43]), block, goal)
    assert expert.phase == "lift"
    synchronize(expert, np.array([.95, 1., .43]), block, goal)
    assert expert.phase == "down"


class Stub:
    variant = "aligned"

    def __init__(self):
        self.calls = []

    def plan(self, q, prev, past, goal):
        self.calls.append([q.clone(), prev.clone()])
        return torch.zeros(8, 3)


def encoder(image):
    return image[:, :2, 0, 0]


def stationary(z, plan):
    return z[:, None, :5].expand(-1, plan.shape[1], -1)


def act(ctl, t, pixel):
    im = np.zeros((64,64,3), dtype=np.uint8)
    im[0,0,0] = pixel
    return ctl.act(t, im, np.array([0., 0., .42]), np.array([.1, .2]))


def test_burst_duration_forecasts_and_lazy_fixed_observations():
    ctl = Control(encoder, Stub(), 4, stationary, [0.01]*3, burst=8)
    for t in range(13):
        act(ctl, t, 0 if t < 2 else 20)
    assert np.flatnonzero(ctl.alarms).tolist() == [2]
    # Commands 2 through 9 are single steps. Tick 10 renews a normal plan,
    # whose first residual is checked at tick 11.
    assert ctl.ages == [0,1,2]+[1]*8+[1,2]
    assert ctl.forecast.shape == (3,2)
    assert ctl.calls == 10 and ctl.encodes == 13
    ctl.reset()
    assert ctl.until == 0 and not ctl.frames and not ctl.alarms
    fixed = Control(encoder, Stub(), 4)
    for t in range(9):
        act(fixed, t, t)
    assert fixed.calls == 3 and fixed.encodes == 5
    assert fixed.policy.calls[-1][1][0].item() == pytest.approx(7/255)


def test_published_results_match_paired_episodes():
    root = Path("docs/robust-cpu")
    results = read(root / "results.json")
    lock = read(root / "test-lock.json")
    split = lock["spec"]["test"]
    expected = {(seed, fit) for seed in range(split["start"], split["start"] + split["count"])
                for fit in lock["spec"]["seeds"]}
    with (root / "episodes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == results["episodes"] == 2 * len(lock["specs"]) * len(expected)
    for kind in ("clean", "pulse"):
        for name, *_ in lock["specs"]:
            group = [r for r in rows if r["kind"] == kind and r["method"] == name]
            summary = results["conditions"][kind][name]
            assert {(int(r["seed"]), int(r["fit"])) for r in group} == expected
            assert len(group) == summary["n"] == len(expected)
            assert sum(r["success"] == "True" for r in group) == summary["holds"]
            if kind == "pulse":
                for key in ("recovery_ms", "renewal_ms", "alarm_ms"):
                    times = [float(r[key]) for r in group if r[key]]
                    assert len(times) == summary[key]["n"]
                    if times:
                        assert np.mean(times) == pytest.approx(summary[key]["mean"])
