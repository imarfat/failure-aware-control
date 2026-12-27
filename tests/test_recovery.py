import numpy as np
import pytest
import torch

from wam.config import load
from wam.evaluate_recovery import score
from wam.pulse import protocol, schedule, step
from wam.recovery_data import Push, handoff
from wam.train_recovery import corrections


def test_protocol_resets_are_disjoint_and_force_is_lateral():
    cfg = protocol()
    seen = set(range(13100))
    for part in ("probe", "train", "holdout", "pilot", "test"):
        start, n = cfg[part]["start"], cfg[part]["count"]
        seeds = range(start, start+n)
        assert not seen.intersection(seeds)
        seen.update(seeds)
    direction = np.array([.6, .8])
    k, force = schedule(load()["disturbance"], 14000, direction, cfg["force_n"])
    assert 15 <= k <= 25
    assert np.linalg.norm(force) == pytest.approx(50)
    assert force @ direction == pytest.approx(0.)


def test_pulse_uses_one_command_without_pose_edit_and_no_residual_load():
    cfg = load()
    with Push(cfg, render=False) as env:
        env.force_n = 50.
        env.reset(14000)
        for t in range(env.k):
            env.step(np.array([0., 0., float(t < 4)]))
        before = env.block
        at = env.d.time
        env.step(np.zeros(3))
        assert env.d.time - at == pytest.approx(.04)
        assert 0 < (env.block - before)[:2] @ env.force / 50 < .04
        assert not env.d.xfrc_applied.any()
        for _ in range(7):
            env.step(np.zeros(3))
        assert .02 < (env.block - before)[:2] @ env.force / 50 < .06
        assert not env.d.xfrc_applied.any()


def test_pulse_restores_previous_load_even_on_failure():
    with Push(load(), render=False) as env:
        env.reset(14001)
        env.d.body("object0").xfrc_applied[:2] = [1., 2.]
        before = env.d.qpos.copy()

        def fail(action):
            np.testing.assert_array_equal(env.d.qpos, before)
            np.testing.assert_array_equal(env.d.body("object0").xfrc_applied[:2], [4., 6.])
            raise RuntimeError("interrupted")

        with pytest.raises(RuntimeError, match="interrupted"):
            step(env, np.zeros(3), np.array([3., 4.]), advance=fail)
        np.testing.assert_array_equal(env.d.body("object0").xfrc_applied[:2], [1., 2.])


def test_handoff_excludes_alarm_before_force_takes_effect():
    row = dict(k=2, alarm=np.array([0, 0, 1, 0, 1, 0]), age=np.array([0, 1, 2, 1, 2, 8]))
    assert handoff(row) == 4
    row["alarm"][4] = 0
    assert handoff(row) == 5


def test_correction_uses_context_frame_and_only_expert_labels(tmp_path):
    cfg = dict(experiment={"train": dict(start=15000, count=1)}, simulation={"task": {"horizon": 5}})
    (tmp_path / "train").mkdir()
    path = tmp_path / "train/15000.npz"
    data = dict(seed=15000, k=1, at=2, source_success=False, success=True,
                alarm=np.array([0, 0, 1, 0, 0]), age=np.arange(5),
                goal=np.array([.1, .2]), grip=np.zeros((5, 3)),
                rgb=np.zeros((5, 1, 1, 3), dtype=np.uint8),
                intended=np.arange(9).reshape(3, 3) / 10, applied=np.full((5, 3), -1.))
    data["rgb"][:, 0, 0, 0] = [10, 25, 30, 40, 50]
    np.savez(path, **data)

    def encoder(x):
        return x[:, :2, 0, 0]

    x, y, mask = corrections(tmp_path, cfg, "train", encoder, "cpu")
    assert x.shape == (3, 12) and x[0, 5].item() == pytest.approx(15/255)
    np.testing.assert_allclose(y[:, 0], data["intended"])
    assert mask.sum(1).tolist() == [3, 2, 1]
    np.savez(path, **(data | {"source_success": True}))
    with pytest.raises(ValueError):
        corrections(tmp_path, cfg, "train", encoder, "cpu")


def test_pulse_scoring_starts_at_first_affected_observation():
    data = {k: np.asarray(v) for k, v in dict(
        seed=1, fit=42, kind="pulse", method="Base-Dense", success=True, k=2, calls=3,
        encodes=9, discarded=4, final_mm=0., contact=False, lateral_mm=23., valid=True,
        block=np.zeros((10, 3)), distance=np.zeros(10), alarm=[0, 0, 1, 0, 1, 0, 0, 0, 0]).items()}
    row = score(data, load()["task"])
    assert row["recovery_ms"] == 0
    assert row["delay_ms"] == 40


def test_published_recovery_comparisons_and_model_locks():
    from pathlib import Path
    from wam.adaptive_setup import read
    from wam.policy import fingerprint

    root = Path("docs/recovery-cpu")
    lock = read(root / "test-lock.json")
    for key, digest in lock.items():
        assert fingerprint(root / f"{key}.json") == digest
    cfg = read(root / "manifest.json")
    assert cfg["protocol_sha256"] == fingerprint(root / "protocol.json")
    for key in ("training", "continued"):
        training = read(root / f"{key}.json")
        assert training["manifest_sha256"] == lock["manifest"]
        for fit in training["fits"].values():
            assert fit["parameters"] == 21272
            assert fit["original_per_batch"] + fit["recovery_per_batch"] == 128
            assert fit["best"]["mixed_l1"] == min(v["mixed_l1"] for v in fit["history"][1:])
    report = read(root / "test.json")
    count = cfg["experiment"]["test"]["count"] * len(cfg["fits"])
    assert report["episodes"] == 2 * len(report["conditions"]["pulse"]) * count
    for kind, methods in report["conditions"].items():
        for row in methods.values():
            assert row["n"] == count and row["holds"] == sum(row["by_fit"].values())
        for mode, change in report["differences"][kind].items():
            continued = mode == "Dense-vs-continued"
            left = methods["Recovery-Dense" if continued else "Recovery-" + mode]
            right = methods["Continued-Dense" if continued else "Base-" + mode]
            delta = left["holds"] - right["holds"]
            assert delta == change["gains"] - change["losses"]
            assert change["final"]["delta_pp"] == pytest.approx(100 * delta/count)
