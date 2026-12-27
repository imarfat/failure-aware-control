from math import inf
import json

import numpy as np
import pytest
import torch

from wam.adaptive import Adaptive, ALL, ERROR, SPREAD, STALL, alarm, stalled, Tick
from wam.adaptive_metrics import detection, matched, paired, recovery
from wam.adaptive_setup import check_splits
from wam.adaptive_trials import freeze
from wam.calibrate import GRID, quantiles, select
from wam.policy import Controller
from wam.policy_rollout import CONDITIONS


def test_disjoint_partitions():
    cfg = dict(warmup=6999, calibration=dict(start=7000, count=40),
               validation=dict(start=7040, count=10), test=dict(start=9000, count=100))
    check_splits(cfg)
    for first in (5000, 6050, 6999, 7003, 7049):
        with pytest.raises(ValueError):
            check_splits(cfg | {"test": dict(start=first, count=12)})


def test_decision_is_locked_for_resumes(tmp_path):
    settings = dict(warmup=6999, calibration=dict(start=7000, count=40),
                    validation=dict(start=8000, count=12), test=dict(start=9000, count=100))
    (tmp_path / "manifest.json").write_text(json.dumps(settings))
    decision = tmp_path / "decision.json"
    decision.write_text('{"threshold": 2}')
    freeze(tmp_path, 1)
    freeze(tmp_path, 1)
    decision.write_text('{"threshold": 3}')
    with pytest.raises(ValueError):
        freeze(tmp_path, 1)


def test_age_quantiles_omit_expiry_and_floor_both_coordinates():
    ticks = [Tick(j, j * i, .01, False, 0, 0, 0) for j in range(9) for i in (0, 1)]
    values, counts = quantiles(ticks)
    assert counts == [2] * 7
    assert values[0] == [1, 1]
    assert values[-1] == pytest.approx([6.65, 1])


def test_interruptions_require_two_commands_and_exclude_expiry():
    lim = [(2, 4)] * 7
    for age in (0, 1, 8):
        assert alarm(age, 100, 100, True, lim, 1., ALL) == 0
    assert alarm(2, 4, 8, True, lim, 2., ALL) == 0
    assert alarm(2, 4.1, 8, False, lim, 2., ALL) == ERROR
    assert alarm(3, 4.1, 8.1, True, lim, 2., ALL) == ALL
    assert alarm(4, 4.1, 8.1, True, lim, 2., SPREAD) == SPREAD
    assert alarm(7, 100, 100, True, lim, inf, ALL) == STALL


def test_stall_requires_four_near_observations_and_insufficient_progress():
    assert stalled([(60, True)] * 3 + [(56, True)])
    assert not stalled([(60, True)] * 3 + [(55, True)])
    assert not stalled([(60, False)] + [(60, True)] * 3)
    assert not stalled([(30, True)] * 4)
    assert not stalled([(60, True)] * 3)


class PolicyStub:
    horizon = 8
    mean = torch.zeros(12)

    def __init__(self):
        self.features = []

    def __call__(self, x):
        self.features.append(x.clone())
        return torch.full((1, 8, 3), len(self.features) * .1)


def encoder(rgb):
    return rgb[:, :2, 0, 0]


def stationary(z, a):
    return z[:, None, :5].expand(-1, 8, -1)


def action(ctl, t, pixel=0, grip=(0., 0., .421)):
    im = np.zeros((64, 64, 3), np.uint8)
    im[0, 0, 0] = pixel
    return ctl.act(t, im, np.array(grip), np.array([.15, 0.]))[0]


def test_interruption_sends_new_command_and_keeps_velocity():
    policy = PolicyStub()
    ctl = Adaptive(encoder, policy, [stationary]*3, threshold=1., enabled=ERROR)
    assert action(ctl, 0) == pytest.approx(.1)
    assert action(ctl, 1) == pytest.approx(.1)
    assert action(ctl, 2, 10) == pytest.approx(.2)
    assert ctl.discarded == 6 and ctl.ticks[-1].alarm == ERROR
    assert ctl.ticks[-1].error_mm == pytest.approx(10000 / 255)
    assert policy.features[-1][0, 5].item() == pytest.approx(10 / 255)
    assert len(ctl.history) == 1
    action(ctl, 3, 10)
    assert ctl.ticks[-1].error_mm == 0 and ctl.encodes == 4
    ctl.reset()
    assert not ctl.ticks and not ctl.calls and ctl.previous is None


def test_expiry_never_discards_and_stall_restarts_history():
    ctl = Adaptive(encoder, PolicyStub(), [stationary]*3)
    for t in range(10):
        action(ctl, t)
    assert (ctl.ticks[8].age, ctl.ticks[8].alarm, ctl.discarded, ctl.calls) == (8, 0, 0, 2)
    ctl = Adaptive(encoder, PolicyStub(), [stationary]*3, enabled=STALL)
    for t in range(7):
        action(ctl, t)
    assert [i for i, x in enumerate(ctl.ticks) if x.alarm] == [3, 6]
    assert ctl.discarded == 10
    for grip in [(0, 0, .45), (.07, 0, .421)]:
        ctl.reset()
        for t in range(5):
            action(ctl, t, grip=grip)
        assert not ctl.discarded


def test_monitor_without_triggers_matches_fixed_queue():
    ctl = Adaptive(encoder, PolicyStub(), [stationary]*3)
    fixed = Controller(encoder, PolicyStub(), 8)
    for t in range(50):
        assert action(ctl, t, t) == action(fixed, t, t)
    assert ctl.calls == fixed.calls == 7
    assert ctl.discarded == fixed.discarded == 0
    assert ctl.encodes == 50 and fixed.encodes == 13


def test_validation_grid_enforces_strict_alarm_cap_and_every_condition():
    def table():
        return {k: dict(plans=100, alarms=5, mean_ms=9, p95_ms=2, successes=5, n=10)
                for k in CONDITIONS}
    tables = {n: table() for n in ["Chunk-2", "Chunk-4", "Chunk-8"] +
              [f"candidate-{i}" for i in range(len(GRID))]}
    tables["candidate-0"]["clean"]["alarms"] = 10
    tables["candidate-1"]["loss"]["mean_ms"] = 10.1
    tables["candidate-2"]["occlusion"]["p95_ms"] = 40.1
    result = select(tables, 10)
    assert result["feasible"] and result["threshold"] == 3
    result = select(tables, 8)
    assert not result["feasible"] and result["fixed"] is None
    assert result["threshold"] == 1.5


def test_detection_and_recovery_boundaries():
    a = np.zeros(50, dtype=int)
    a[[12, 19]] = 1
    assert detection(a, 16, "shift", 3) == 120
    assert detection(a, 16, "loss", 3) == 80
    assert detection(a, 16, "occlusion", 3) is None
    assert detection(a, 15, "shift", 3) is None
    assert detection(a, 19, "shift", 3) == 0
    task = dict(tolerance=.030, hold=5)
    assert recovery([.030]*4 + [.031] + [.03]*5, 0, task) == 200
    assert recovery([.031] + [.03]*4, 0, task) is None


def test_exclude_across_fits_and_keep_clean_controls():
    rows = [dict(seed=1, fit=f, kind=k, valid=(k == "clean" or f == 43))
            for f in (42, 43) for k in ("shift", "clean")]
    assert matched(rows) == [1]
    assert [r["matched"] for r in rows] == [False, True, False, True]
    a = [dict(seed=1, fit=f, success=(f == 42)) for f in (42, 43)]
    b = [r | {"success": False} for r in a]
    assert paired(a, b, "success")["ci95_pp"] == [50., 50.]
    with pytest.raises(ValueError):
        paired(a, b[:1], "success")


def test_forecast_index_tracks_age_for_a_moving_block():
    def moving(z, a):
        path = stationary(z, a).clone()
        path[0, :, 0] += torch.arange(1, 9) / 255.
        return path

    ctl = Adaptive(encoder, PolicyStub(), [moving]*3, threshold=1., enabled=ERROR)
    for t in range(10):
        action(ctl, t, t)
    assert max(r.error_mm for r in ctl.ticks) < .001
    assert ctl.discarded == 0 and ctl.ticks[9].age == 1


def test_disagreement_only_interrupts_with_an_accurate_mean():
    def offset(dx):
        def model(z, a):
            path = stationary(z, a).clone()
            path[:, :, 0] += dx
            return path
        return model

    ctl = Adaptive(encoder, PolicyStub(), [offset(-.003), stationary, offset(.003)],
                   threshold=2., enabled=ALL)
    for t in range(3):
        action(ctl, t)
    assert ctl.ticks[2].error_mm == pytest.approx(0.)
    assert ctl.ticks[2].spread_mm == pytest.approx(3.)
    assert ctl.ticks[2].alarm == SPREAD
    assert ctl.discarded == 6


def test_trigger_overlap_and_episode_summary(tmp_path):
    import csv
    from wam.adaptive_metrics import episode, summarize
    from wam.adaptive_report import examples

    data = {k: np.asarray(v) for k, v in dict(
        fit=42, seed=9000, kind="shift", method="Adaptive", k=16, valid=True,
        contact=False, success=True, calls=8, encodes=50, discarded=4, final_mm=0.,
        distance=np.zeros(51), alarm=np.zeros(50, dtype=int), dropped=np.zeros(50, dtype=int),
        timing=np.ones((50, 4))).items()}
    data["alarm"][16] = ERROR | SPREAD
    data["dropped"][16] = 4
    sim = dict(task=dict(tolerance=.03, hold=5), disturbance=dict(duration=3))
    row = episode(data, sim, "Adaptive")
    result = summarize([row], 50)
    assert result["alarms"] == 1 and result["discarded"] == 4
    assert result["causes"] == {"error": 1, "spread": 1, "stall": 0}
    assert result["detected"] == 1 and result["median_delay_ms"] == 0
    row.pop("timing")
    row["matched"] = True
    with (tmp_path / "episodes.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        writer.writeheader()
        writer.writerows([row, row | {"method": "Chunk-8", "success": False}])
    assert examples(tmp_path)["success"]["delay_ms"] == 0


def test_paired_figure_uses_saved_measurements(tmp_path):
    from pathlib import Path
    from PIL import Image
    from wam.adaptive_report import paired_chart

    source = Path(__file__).resolve().parents[1] / "docs/adaptive-cpu/paired-latency.json"
    saved = tmp_path / source.name
    saved.write_bytes(source.read_bytes())
    paired_chart(tmp_path)
    assert saved.read_bytes() == source.read_bytes()
    with Image.open(tmp_path / "paired-latency.png") as graph:
        graph.verify()
    data = json.loads(saved.read_text())
    for condition, ratios in data["cuda_over_cpu"].items():
        for name, ratio in ratios.items():
            cpu, gpu = (data["devices"][d]["conditions"][condition][name] for d in ("cpu", "cuda"))
            assert cpu["episodes"] == gpu["episodes"]
            assert gpu["inference_ms"] / cpu["inference_ms"] == pytest.approx(ratio)
