from pathlib import Path
import tomllib

import numpy as np
import pytest
import torch

from wam.adaptive import Adaptive, ERROR
from wam.adaptive_metrics import episode
from wam.adaptive_setup import starts
from wam.adaptive_trials import filename, record
from wam.efficient import Residual
from wam.efficient_setup import CELLS, check_design, controls
from wam.efficient_validate import select
from wam.policy import Controller


class Policy:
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


def command(ctl, t, pixel):
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[0, 0, 0] = pixel
    return ctl.act(t, rgb, np.array([t * .001, 0, .421]), np.array([.15, 0.]))[0]


def test_dense_equivalence_with_identical_residual_thresholds():
    ctl = Residual(encoder, Policy(), [stationary]*3, range(2, 8), threshold=4.)
    ref = Adaptive(encoder, Policy(), [stationary]*3, threshold=4., enabled=ERROR)
    for t in range(50):
        pixel = 25 * (t // 9)
        assert command(ctl, t, pixel) == command(ref, t, pixel)
    assert ctl.calls == ref.calls and ctl.discarded == ref.discarded > 0
    assert ctl.encodes == ref.encodes == 50
    assert [r.alarm for r in ctl.ticks] == [r.alarm for r in ref.ticks]


def test_sparse_renewal_uses_last_two_frames_and_exact_discard_count():
    policy = Policy()
    states = []

    def model(z, actions):
        states.append(z)
        return stationary(z, actions)

    ctl = Residual(encoder, policy, [model], (2, 4, 6), threshold=20.)
    for t, pixel in enumerate([0, 0, 0, 50, 60]):
        command(ctl, t, pixel)
    assert ctl.ticks[3].error_mm is None and not ctl.ticks[3].alarm
    assert ctl.ticks[4].alarm == ERROR and ctl.discarded == 4
    assert len(states) == ctl.calls == 2 and ctl.encodes == 4
    for value in (policy.features[-1], states[-1]):
        assert value[0, 5].item() == pytest.approx(10 / 255)
        assert value[0, 7].item() == pytest.approx(.001)
    command(ctl, 5, 65)
    ctl.reset()
    assert ctl.pending is None and not ctl.ticks and not ctl.encodes
    command(ctl, 0, 90)
    assert not states[-1][0, 5:].any()


def test_sparse_expiry_and_action_queue_match_uninterrupted_execution():
    ctl = Residual(encoder, Policy(), [stationary], (2, 4, 6))
    fixed = Controller(encoder, Policy(), 8)
    for t in range(50):
        assert command(ctl, t, t) == command(fixed, t, t)
    for x, y in zip(ctl.policy.features, fixed.policy.features, strict=True):
        torch.testing.assert_close(x, y)
    assert ctl.encodes == 31 and ctl.calls == 7 and ctl.discarded == 0
    assert [r.age for r in ctl.ticks if r.error_mm is not None] == [2, 4, 6] * 6


def test_forecast_index_and_age_specific_limits():
    def moving(z, actions):
        path = stationary(z, actions).clone()
        path[:, :, 0] += torch.arange(1, 9) * .010
        return path

    ctl = Residual(encoder, Policy(), [moving], (2, 4, 6), [1, 21, 1, 39, 1, 1, 1], 1.)
    for t in range(5):
        command(ctl, t, 0)
    assert ctl.ticks[2].error_mm == pytest.approx(20.) and not ctl.ticks[2].alarm
    assert ctl.ticks[4].error_mm == pytest.approx(40.) and ctl.ticks[4].alarm


def test_independent_comparisons_and_frozen_reference():
    cfg = dict(reference_rule=dict(limits_mm={"42": [(2., 1.)]*7}, threshold=3.),
               ages=[2, 4, 6], single_index=0)
    limits = {"42": {"one": [4.]*7, "three": [5.]*7}}
    base = {42: {"Chunk-8": Controller(encoder, Policy(), 8)}}
    args = (cfg, base, [stationary]*3, limits, 1.5)
    assert "Combined" not in controls(*args, combined=False)[42]
    group = controls(*args)[42]
    assert group["Adaptive"].threshold == group["Error-only"].threshold == 3.
    for name, (single, sparse) in CELLS.items():
        ctl = group[name]
        assert len(ctl.models) == (1 if single else 3)
        assert ctl.ages == set(cfg["ages"] if sparse else range(2, 8))
        assert ctl.limits == limits["42"]["one" if single else "three"]
        assert ctl.threshold == 1.5


def test_shared_multiplier_requires_both_forecasters_below_cap():
    cfg = dict(clean_limit=.02, multipliers=[1., 1.5, 2.])
    rows = [dict(method=f"{name}-{v}", alarms=int(v == 1. or name == "Single" and v == 1.5),
                 calls=50) for name in ("Dense", "Single") for v in cfg["multipliers"]]
    result = select(cfg, rows)
    assert result["threshold"] == 2. and result["sensitivity_pass"]
    rows[-1]["alarms"] = 1
    assert not select(cfg, rows)["sensitivity_pass"]


def test_all_partitions_disjoint_from_published_experiments():
    spec = tomllib.loads(Path("configs/efficient.toml").read_text())
    check_design(spec)
    invalid = spec | {"full": spec["full"] | {"test": spec["pilot"]["validation"]}}
    with pytest.raises(ValueError):
        check_design(invalid)
    with pytest.raises(ValueError):
        check_design(spec | {"multipliers": [2., 1.]})
    seen = set(range(10000))
    assert "test" not in spec["pilot"]
    for profile in ("pilot", "full"):
        for split in spec[profile]:
            seeds = starts(spec[profile], split)
            assert seeds and seen.isdisjoint(seeds)
            seen.update(seeds)


def test_skipped_frames_saved_without_pickle_and_scored(tmp_path, monkeypatch):
    cfg = dict(simulation=dict(task=dict(tolerance=.03, hold=5), disturbance=dict(duration=3)))
    ctl = Residual(encoder, Policy(), [stationary], (2, 4, 6), threshold=10.)
    for t in range(8):
        command(ctl, t, 0 if t < 3 else 30)
    data = dict(seed=10100, kind="shift", valid=True, success=True, contact=False, calls=ctl.calls,
                encodes=ctl.encodes, discarded=ctl.discarded, k=3, distance=np.zeros(9),
                timing=np.zeros((8, 4)), final_mm=0.)
    monkeypatch.setattr("wam.adaptive_trials.rollout", lambda *args, **kwargs: data)
    case = (42, 10100, "shift", "Combined")
    (tmp_path/"test.json").write_text("{}")
    out = tmp_path/"test"
    out.mkdir()
    record(None, cfg, out, *case, ctl)
    with np.load(out / filename(*case), allow_pickle=False) as d:
        assert np.isnan(d["error_mm"][3]) and np.isnan(d["spread_mm"]).all()
        row = episode(d, cfg["simulation"], "Combined")
    assert row["alarms"] == row["error"] == 1
    assert row["delay_ms"] == 40 and row["discarded"] == 4


def test_published_comparisons_use_locked_inputs_and_matched_denominators():
    from wam.adaptive_setup import read
    from wam.efficient_report import NAMES
    from wam.policy import fingerprint

    root = Path("docs/efficient-cpu")
    cfg = read(root / "manifest.json")
    decision = read(root / "decision.json")
    lock = read(root / "test.json")
    for key in ("manifest", "decision"):
        assert fingerprint(root / f"{key}.json") == lock[key]
    results = read(root / "results.json")
    timing = read(root / "latency.json")
    assert results["threshold"] == decision["threshold"]
    test = set(starts(cfg, "test"))
    excluded = set(results["excluded_shift_seeds"])
    assert excluded <= test
    assert results["trials"] == len(test) * len(cfg["fits"]) * 4 * len(NAMES)
    for kind, table in results["conditions"].items():
        retained = test - excluded if kind == "shift" else test
        assert timing["cases"][kind] == sorted(retained)[:12]
        n = len(retained) * len(cfg["fits"])
        for name in NAMES:
            row = table[name]
            assert row["episodes"] == n
            assert row["successes"] == sum(row["holds_by_fit"].values())
            assert row["success_pct"] == pytest.approx(100 * row["successes"] / n)
            assert timing["conditions"][kind][name]["episodes"] == len(timing["cases"][kind]) * len(cfg["fits"])
        for pair, stats in results["paired"][kind].items():
            left, right = pair.split(" minus ")
            delta = table[left]["success_pct"] - table[right]["success_pct"]
            assert stats["final"]["delta_pp"] == pytest.approx(delta)
