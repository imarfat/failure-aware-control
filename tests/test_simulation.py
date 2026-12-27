import numpy as np
import pytest

from wam.collect import rollout
from wam.config import load
from wam.disturbances import Event
from wam.simulator import Fetch


@pytest.fixture(scope="module")
def cfg():
    return load()


@pytest.fixture(scope="module")
def runs(cfg):
    with Fetch(cfg["task"]) as sim:
        return {kind: rollout(sim, cfg, 0, kind)
                for kind in ("clean", "shift", "loss", "occlusion")}


def test_seeded_replay_and_dimensions(cfg, runs):
    a = runs["clean"]
    assert a["success"] and a["valid"]
    assert a["rgb"].shape == (51, 64, 64, 3) and a["rgb"].dtype == np.uint8
    assert a["grip"].shape == a["block"].shape == (51, 3)
    assert a["applied"].shape == (50, 3)
    assert np.abs(a["applied"]).max() <= 1
    with Fetch(cfg["task"]) as env:
        b = rollout(env, cfg, 0, "clean")
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])


def test_camera_projection_and_hidden_goal(cfg):
    with Fetch(cfg["task"]) as env:
        for seed in range(5):
            env.reset(seed)
            rgb = env.frame()
            y, x = np.where((rgb[:, :, 0] > 170) & (rgb[:, :, 1] < 130))
            assert len(x) >= 9
            np.testing.assert_allclose([x.mean(), y.mean()], env.pixel(), atol=1.5)
            assert env.m.site("target0").rgba[3] == 0


def test_shift_timing_and_direction(runs):
    clean, shift = runs["clean"], runs["shift"]
    k = shift["k"]
    assert 15 <= k <= 25
    np.testing.assert_array_equal(shift["rgb"][:k], clean["rgb"][:k])
    delta = shift["block"][k, :2] - clean["block"][k, :2]
    assert np.linalg.norm(delta) == pytest.approx(.04)
    assert delta @ (clean["goal"] - clean["block"][0, :2]) == pytest.approx(0)
    assert shift["valid"] and shift["success"]


def test_free_joint_velocity_and_invalid_overlap(cfg):
    with Fetch(cfg["task"], render=False) as env:
        env.reset(0)
        v = env.d.qvel.copy()
        stamp = env.d.time
        assert not env.shift(env.grip[:2] - env.block[:2])
        np.testing.assert_array_equal(env.d.qvel, v)
        assert env.d.time == stamp


def test_occlusion_only_changes_three_images(runs):
    a, b = runs["clean"], runs["occlusion"]
    k = b["k"]
    np.testing.assert_array_equal(a["block"], b["block"])
    mask = np.any(a["rgb"] != b["rgb"], axis=-1)
    np.testing.assert_array_equal(np.where(mask.any(axis=(1, 2)))[0], np.arange(k, k + 3))
    assert mask[k].sum() == 144
    np.testing.assert_array_equal(mask[k], mask[k + 2])


def test_loss_is_after_observation_k(runs):
    b = runs["loss"]
    k = b["k"]
    np.testing.assert_array_equal(runs["clean"]["block"][:k + 1], b["block"][:k + 1])
    expected = b["intended"].copy()
    expected[k:k + 3] = 0
    np.testing.assert_array_equal(b["applied"], expected)
    assert np.any(b["intended"][k:k + 3])


def test_training_interventions(cfg):
    d = cfg["disturbance"]
    e = Event.sample(d, "correction", 4, np.array([0, 1]))
    assert .015 <= np.linalg.norm(e.delta) <= .030
    e = Event.sample(d, "explore", 4, np.array([0, 1]))
    action = np.zeros(3)
    np.testing.assert_array_equal(e.apply(e.k - 1, action), action)
    assert np.any(e.apply(e.k, action))
    np.testing.assert_array_equal(e.apply(e.k + 3, action), action)


def test_contact_collection_and_matched_testing(runs, tmp_path):
    import json
    from wam.evaluate_encoder import paired_frames, summarize

    manifest = {"arguments": {"start": 0, "count": 1}, "config": load()}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    for kind in ("clean", "occlusion"):
        np.savez(tmp_path / f"000000-{kind}.npz", **runs[kind])
    with pytest.raises(ValueError, match="overlap"):
        list(paired_frames(tmp_path, {0}))
    pair, = paired_frames(tmp_path, set())
    assert pair["masked"].sum() == 3
    assert pair["matched"].sum() == 6
    assert pair["contact"].any() and not pair["contact"][0]
    assert pair["pixel"].shape == (54, 2)
    assert summarize(np.array([5., 15., 20., 40.]))["within_10mm_pct"] == 25.
    assert summarize(np.array([])) == {"frames": 0}
