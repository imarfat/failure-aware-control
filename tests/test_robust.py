import csv
import json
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
from wam import robust_trials
from wam.config import load
from wam.experiment import freeze_inputs
from wam.policy import fingerprint
from wam.traces import validate_trace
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


def sparse(model=stationary, horizon=50):
    return Control(encoder, Stub(), 4, model, [.01, .02, .03], burst=8,
                   sparse=True, horizon=horizon)


def test_sparse_skips_age_two_and_uses_age_three_forecast_and_limit():
    def moving(z, plan):
        prediction = stationary(z, plan).clone()
        prediction[0, :, 0] = torch.tensor([0., .5, .25])
        return prediction

    ctl = sparse(moving)
    for t, pixel in enumerate([0, 0, 255]):
        act(ctl, t, pixel)
    assert ctl.encodes == 2 and ctl.calls == 1
    # 70/255 differs from the third prediction by 24.5 mm, below 30 mm.
    act(ctl, 3, 70)
    assert ctl.encodes == 3 and not any(ctl.alarms)
    act(ctl, 4, 71)
    assert ctl.encodes == 4 and ctl.calls == 2
    assert ctl.policy.calls[-1][1][0].item() == pytest.approx(70/255)


def test_sparse_consumes_queued_commands_until_expiry_or_alarm():
    class Numbered(Stub):
        def plan(self, q, prev, past, goal):
            super().plan(q, prev, past, goal)
            return (torch.arange(8)[:, None].expand(8, 3) + 10*len(self.calls)) / 100

    ctl = sparse()
    ctl.policy = Numbered()
    commands = [act(ctl, t, pixel)[0] for t, pixel in enumerate([0, 0, 255, 0, 0, 255, 255])]
    np.testing.assert_allclose(commands, [.10, .11, .12, .13, .20, .30, .40])


def test_sparse_alarm_recovers_skipped_history_and_resumes_after_eight_commands():
    spans = []

    def predict(z, plan):
        spans.append(plan.shape[1])
        return stationary(z, plan)

    ctl = sparse(predict)
    for t, pixel in enumerate([0, 0, 127, 255]):
        act(ctl, t, pixel)
    assert ctl.alarms == [False, False, False, True]
    assert ctl.encodes == 4 and ctl.discarded == 5
    assert ctl.policy.calls[-1][1][0].item() == pytest.approx(127/255)
    for t in range(4, 11):
        act(ctl, t, 255 * (t % 2))
    assert ctl.calls == 9 and spans == [3]
    act(ctl, 11, 0)
    assert ctl.calls == 10 and spans == [3, 3]
    act(ctl, 12, 4)  # 15.7 mm exceeds the age-one limit.
    assert np.flatnonzero(ctl.alarms).tolist() == [3, 12]
    assert ctl.calls == 11 and spans == [3, 3]
    ctl.reset()
    act(ctl, 0, 40)
    q, prev = ctl.policy.calls[-1]
    torch.testing.assert_close(q, prev)
    assert ctl.calls == ctl.encodes == 1 and spans == [3, 3, 3]


@pytest.mark.parametrize("horizon,expected", [(1, []), (2, [1]), (3, [1]), (4, [3]),
                                               (5, [3]), (50, [3]*12+[1])])
def test_sparse_predicts_only_through_last_reachable_check(horizon, expected):
    spans = []

    def predict(z, plan):
        spans.append(plan.shape[1])
        return stationary(z, plan)

    ctl = sparse(predict, horizon)
    for t in range(horizon):
        act(ctl, t, 0)
    assert spans == expected
    with pytest.raises(ValueError, match="terminal"):
        act(ctl, horizon, 0)


def test_sparse_final_alarm_consumes_last_observation_without_new_forecast():
    ctl = sparse(horizon=50)
    for t in range(50):
        act(ctl, t, 255 if t == 49 else 0)
    assert np.flatnonzero(ctl.alarms).tolist() == [49]
    assert ctl.calls == 14 and ctl.forecast is None


def test_sparse_trace_rejects_skipped_alarms_and_false_encoding_counts(pulse_trace):
    # Thirteen renewals plus twelve pairs of checks and the check at 49.
    pulse_trace.update(method=np.asarray("sparse"), age=np.array([0]+[1,2,3,4]*12+[1]),
                       alarm=np.zeros(50, bool), encodes=np.asarray(38),
                       calls=np.asarray(13), discarded=np.asarray(48))
    validate_trace(pulse_trace, load(), force_n=50.)
    with pytest.raises(ValueError, match="encoding"):
        validate_trace(pulse_trace | dict(encodes=np.asarray(50)), load(), force_n=50.)
    pulse_trace["alarm"][2] = True
    with pytest.raises(ValueError, match="age or alarm"):
        validate_trace(pulse_trace, load(), force_n=50.)


def test_sparse_calibration_uses_frozen_fits_and_disjoint_resets():
    rule = read(robust_trials.SPARSE_CONFIG)
    lock = read("docs/robust-cpu/test-lock.json")
    assert rule["encoder_sha256"] == lock["frozen"]["runs/encoder-42/best.pt"]
    assert rule["model_101_sha256"] == lock["frozen"]["runs/dynamics-gpu/model-101/best.pt"]
    assert rule["calibration"] == dict(start=23000, count=48, method="clean Fixed-4",
                                       quantile=.99, floor_mm=1)
    assert rule["validation"] == dict(start=24000, count=24, multiplier=1.)
    for split, first in (("sparse", 25000), ("replication", 26000)):
        assert robust_trials.partition(lock["spec"], split) == dict(start=first, count=100)
    for fit, entry in rule["fits"].items():
        assert entry["policy_sha256"] == lock["hashes"][f"runs/robust-cpu/r3/aligned-{fit}.pt"]
    expected_mm = [[8.562168683856722, 14.960862696170807, 22.45649741962552],
                   [8.627770552411675, 16.204680781811476, 23.607639130204916],
                   [11.084015313535911, 14.861287083476782, 22.46967889368534]]
    assert [rule["fits"][str(f)]["limits_mm"] for f in lock["spec"]["seeds"]] == expected_mm


def test_sparse_rejects_changed_weights_calibration_and_split(tmp_path, monkeypatch):
    rule = read(robust_trials.SPARSE_CONFIG)
    config = tmp_path / "sparse.json"
    monkeypatch.setattr(robust_trials, "SPARSE_CONFIG", config)
    policy = tmp_path / "r3/aligned-42.pt"
    model = tmp_path / "model-101/best.pt"
    vision = tmp_path / "encoder.pt"
    for path in (policy, model, vision):
        path.parent.mkdir(exist_ok=True)
        path.write_text(path.name)
    rule["fits"]["42"]["policy_sha256"] = fingerprint(policy)
    rule["encoder_sha256"] = fingerprint(vision)
    rule["model_101_sha256"] = fingerprint(model)
    config.write_text(json.dumps(rule))
    policy.with_suffix(".json").write_text(json.dumps(dict(
        variant="aligned", seed=42, iteration=3, sha256=fingerprint(policy))))
    (tmp_path/"run.json").write_text(json.dumps(dict(encoder=str(vision), seeds=[101, 202])))
    (tmp_path/"manifest.json").write_text("{}")
    cfg = dict(policies=tmp_path, dynamics=tmp_path, hashes={}, rule={}, forward_seed=101, single_index=0)
    spec = dict(source=str(tmp_path), seeds=[42], test=dict(start=22000, count=100))
    specs = [["sparse", 3, "aligned", "sparse", [42]]]
    limits = robust_trials.sparse_limits(cfg, policy, 42)
    np.testing.assert_array_equal(limits, np.array(rule["fits"]["42"]["limits_mm"])/1000)
    for path in (vision, model, policy):
        path.write_text("changed")
        with pytest.raises(ValueError, match="checkpoints"):
            robust_trials.sparse_limits(cfg, policy, 42)
        path.write_text(path.name)
    with pytest.raises(ValueError, match="checkpoints"):
        robust_trials.sparse_limits(cfg | dict(single_index=1), policy, 42)

    def identity():
        return robust_trials.trial_inputs(tmp_path, spec, cfg, specs, "sparse", 1)

    lock = tmp_path/"settings.json"
    saved = freeze_inputs(lock, identity())
    assert saved["rule"] == dict(sparse=rule, monitored_ages=[1, 3])
    assert saved["inputs"][str(config)] == fingerprint(config)
    rule["fits"]["42"]["limits_mm"][0] += 1
    config.write_text(json.dumps(rule))
    with pytest.raises(ValueError, match="lock"):
        freeze_inputs(lock, identity(), create=False)
    rule["sparse"]["start"] = 24001
    config.write_text(json.dumps(rule))
    with pytest.raises(ValueError, match="Overlapping"):
        identity()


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
