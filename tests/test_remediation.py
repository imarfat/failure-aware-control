"""Known counterexamples from the release audit. No archived weights required."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from wam.adaptive_metrics import episode, paired
from wam.config import load
from wam.experiment import freeze_inputs, read_record, save_record
from wam.policy import fingerprint
from wam.robust_policy import Chunk, load_chunk
from wam.robust_report import score
from wam.robust_trials import checkpoint, sibling, trial_inputs
from wam.train_robust import examples


def model_file(folder, value):
    path = folder/"r3/aligned-42.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(value)
    path.with_suffix(".json").write_text(json.dumps(dict(
        variant="aligned", seed=42, iteration=3, sha256=fingerprint(path))))
    return path


def test_separate_checkpoints_even_with_suffix(tmp_path):
    root = tmp_path/"robust-cpu-review"
    learner = model_file(root, b"learner")
    expert = model_file(tmp_path/"robust-expert-review", b"expert")
    assert checkpoint(root, 3, "aligned", 42) == learner
    assert checkpoint(root, 3, "expertfit", 42) == expert
    assert sibling(root, "sync") == tmp_path/"robust-sync-review"
    with pytest.raises(ValueError):
        checkpoint(tmp_path/"custom", 3, "expertfit", 42)
    expert.unlink()
    expert.symlink_to(learner)
    expert.with_suffix(".json").write_bytes(learner.with_suffix(".json").read_bytes())
    with pytest.raises(ValueError, match="identical"):
        checkpoint(root, 3, "expertfit", 42)


def test_checkpoint_cannot_impersonate_another_fit(tmp_path):
    path = tmp_path/"r3/aligned-42.pt"
    path.parent.mkdir()
    torch.save(dict(variant="aligned", seed=43, iteration=3, model=Chunk("aligned").state_dict()), path)
    with pytest.raises(ValueError, match="metadata"):
        load_chunk(path)


def test_validation_identity_and_read_only_verification(tmp_path):
    root = tmp_path/"robust-cpu"
    model = model_file(root, b"a")
    (tmp_path/"manifest.json").write_text("{}")
    spec = dict(seeds=[42], source=str(tmp_path), validation=dict(start=21, count=1))
    cfg = dict(rule={"threshold": 3}, hashes={})
    specs = [["test-model", 3, "aligned", "4", [42]]]
    lock = root/"settings.json"

    def inputs():
        return trial_inputs(root, spec, cfg, specs, "validation", 1)

    with pytest.raises(ValueError):
        freeze_inputs(lock, inputs(), create=False)
    assert not lock.exists()
    freeze_inputs(lock, inputs())
    original = lock.read_bytes()
    cfg["rule"]["threshold"] = 4
    with pytest.raises(ValueError):
        freeze_inputs(lock, inputs())
    cfg["rule"]["threshold"] = 3
    model.write_bytes(b"b")
    with pytest.raises(ValueError, match="checkpoint"):
        inputs()
    assert lock.read_bytes() == original


def test_resume_rejects_relabelled_tampered_or_unlocked_trace(tmp_path):
    lock, path = tmp_path/"lock.json", tmp_path/"one.npz"
    freeze_inputs(lock, {"workers": 2})
    save_record(path, lock, x=np.arange(4))
    np.testing.assert_array_equal(read_record(path, lock)["x"], np.arange(4))
    with pytest.raises(FileExistsError):
        save_record(path, lock, x=np.arange(1))
    other = tmp_path/"two.npz"
    other.write_bytes(path.read_bytes())
    with pytest.raises(ValueError):
        read_record(other, lock)
    with np.load(path) as d:
        checksum = d["checksum"]
    np.savez(path, x=np.arange(3), checksum=checksum)
    with pytest.raises(ValueError):
        read_record(path, lock)
    np.savez(path, x=np.arange(4))
    with pytest.raises(ValueError):
        read_record(path, lock)


@pytest.mark.parametrize("key,bad", [
    ("block", np.tile([1.4, .75, .42], (5, 1))), ("applied", np.zeros((0, 3))),
    ("applied", np.full((50, 3), 1.2)), ("final_mm", 999.), ("distance", np.ones(51)),
    ("timing", np.full((50, 4), np.nan)), ("force", [0., -50.]), ("k", 24),
    ("calls", 0), ("encodes", 51), ("discarded", 2), ("age", np.zeros(50, int)),
    ("alarm", np.zeros(50, int)), ("success", False), ("lateral_mm", 42.),
])
def test_bad_traces_never_score(pulse_trace, key, bad):
    pulse_trace["method"] = np.asarray("dense")
    assert score(pulse_trace, load()["task"])["alarm_ms"] == 40
    with pytest.raises(ValueError):
        score(pulse_trace | {key: np.asarray(bad)}, load()["task"])


def test_loss_boundary_and_first_hold(pulse_trace):
    d = pulse_trace | dict(kind=np.asarray("loss"), dropped=np.where(
        pulse_trace["alarm"], 8-pulse_trace["age"], 0))
    loss = episode(d, load(), "Adaptive")
    assert (loss["pre_event"], loss["delay_ms"], loss["recovery_ms"]) == (1, 40, 0)
    shift = episode(d | {"kind": np.asarray("shift")}, load(), "Adaptive")
    assert (shift["pre_event"], shift["delay_ms"], shift["recovery_ms"]) == (0, 0, 40)
    # A five-frame run starting at k cannot be counted for command loss.
    d["distance"][:] = .1
    d["distance"][23:28] = 0.
    assert episode(d, load(), "Adaptive")["recovery_ms"] is None


def test_runtime_guards_survive_optimization():
    program = """
import numpy as np
from unittest.mock import patch, MagicMock
from wam.adaptive_report import views
from wam.adaptive_metrics import episode
env = MagicMock()
env.shift.return_value = False
env.m.tex_data.size = 3
with patch('wam.adaptive_report.Fetch') as fetch, patch('wam.adaptive_report.mj.Renderer'):
    fetch.return_value.__enter__.return_value = env
    try:
        views(dict(seed=1, k=0, block=[np.zeros(3)], delta=np.zeros(2)), {})
    except ValueError as e:
        if 'shift' not in str(e):
            raise
    else:
        raise RuntimeError('Invalid shift passed')
    env.shift.assert_called_once()
d = {k: np.asarray(v) for k, v in dict(seed=0, fit=1, kind='clean', method='Adaptive',
     k=2, valid=True, contact=False, success=False, calls=1, encodes=4, discarded=2,
     final_mm=20., timing=np.ones((4,4)), alarm=np.zeros(4), dropped=np.zeros(4)).items()}
try:
    episode(d, {}, 'Adaptive')
except ValueError as e:
    if 'discarded' not in str(e):
        raise
else:
    raise RuntimeError('Bad discarded count passed')
"""
    subprocess.run([sys.executable, "-O", "-c", program], check=True)


def test_duplicate_pairs_cannot_disappear_into_dictionary():
    case = dict(seed=1, fit=42, success=True)
    with pytest.raises(ValueError, match="Duplicate"):
        paired([case, case], [case], "success")


def test_clipping_is_lossy_at_diagonal():
    q = torch.tensor([[0., 0., 0., 0., .42]])
    _, actions, mask = examples(q, torch.ones(2), torch.tensor([[1., 1., 0.]]), 0, "aligned")
    assert mask.sum() == 1
    torch.testing.assert_close(actions[0, 0], torch.tensor([1., 0., 0.]))


def test_paired_interval_resamples_resets_with_unequal_plan_counts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from reanalyze import compare

    # Two plans share reset 10. Reset 20 has only one plan.
    data = dict(state=np.zeros((3, 10)), intended=np.zeros((3, 8, 3)),
                physical=np.zeros((3, 8, 2)), contact=np.zeros((3, 8), bool),
                kind=np.array(["clean"]*3), seed=np.array([10, 20, 10]), start=np.array([0, 0, 8]))

    def predictor(errors_mm):
        def predict(z, a):
            y = z.new_zeros((3, 8, 5))
            y[:, :, 0] = z.new_tensor(errors_mm)[:, None] / 1000
            return y
        return predict

    groups, _ = compare(data, {"cpu": [predictor([2, 6, 2])]*3,
                               "gpu": [predictor([3, 2, 5])]*3})
    clean = groups["clean"]
    assert clean["mean_mm"] == pytest.approx(dict(cpu=10/3, gpu=10/3, stationary=0))
    # Per-reset differences are +2 and -4 mm, despite equal pooled means.
    assert clean["gpu_minus_cpu_reset_mean_mm"] == pytest.approx(-1)
    assert clean["paired_reset_ci95_mm"] == pytest.approx([-4, 2])


def test_rehearsal_cache_tracks_input_bytes_and_cache_contents(tmp_path, monkeypatch):
    from wam.train_robust import cache_clean

    monkeypatch.chdir(tmp_path)
    folder = Path("data/encoder-v1/train/clean")
    folder.mkdir(parents=True)
    for seed in range(1000, 1400):
        (folder/f"{seed:06d}-clean.npz").touch()
    Path("encoder.pt").write_bytes(b"frozen")
    Path("run.json").write_text('{"encoder":"encoder.pt"}')
    cfg = dict(policies=".", hashes={"encoder.pt": fingerprint("encoder.pt")})
    torch.save([42], "clean.pt")
    with pytest.raises(ValueError, match="lock"):
        cache_clean(tmp_path, cfg)
    freeze_inputs(tmp_path/"clean-lock.json", dict(
        encoder=fingerprint("encoder.pt"), cache=fingerprint("clean.pt"),
        files={p.name: fingerprint(p) for p in folder.iterdir()}))
    assert cache_clean(tmp_path, cfg) == [42]
    sample = folder/"001005-clean.npz"
    sample.write_bytes(b"changed")
    with pytest.raises(ValueError, match="lock"):
        cache_clean(tmp_path, cfg)
    sample.write_bytes(b"")
    torch.save([99], "clean.pt")
    with pytest.raises(ValueError, match="lock"):
        cache_clean(tmp_path, cfg)


def test_comparison_uses_one_archive_and_intended_actions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from reanalyze import compare

    seen = []

    def predictor(z, a):
        seen.append((z.clone(), a.clone()))
        return torch.cat((a, torch.zeros_like(a[..., :2])), -1)

    data = dict(state=np.zeros((1, 10), np.float32), intended=np.zeros((1, 8, 3), np.float32),
                applied=np.ones((1, 8, 3)), physical=np.zeros((1, 8, 2)), kind=np.array(["clean"]),
                contact=np.zeros((1, 8), bool), seed=np.array([19]), start=np.array([0]))
    data["intended"][0, :, :2] = [.003, .004]
    groups, _ = compare(data, {label: [predictor]*3 for label in ("cpu", "gpu")})
    assert len(seen) == 6
    for z, a in seen:
        np.testing.assert_array_equal(z, data["state"])
        np.testing.assert_array_equal(a, data["intended"])
    assert groups["clean"]["mean_mm"] == pytest.approx(dict(cpu=5., gpu=5., stationary=0.))


def test_dynamics_latency_keeps_raw_samples_and_excludes_warmup(monkeypatch):
    from wam import evaluate_dynamics

    # Each warmup reads the start clock only. The two measured calls take 1 and 3 ms.
    clock = iter(i*1_000_000 for i in [0, 9, 10, 11, 14, 15, 24, 25, 26, 29])
    monkeypatch.setattr(evaluate_dynamics, "perf_counter_ns", lambda: next(clock))
    models = [lambda z, a: z[:, None, :5]]*3
    stats, raw = evaluate_dynamics.latency(models, torch.zeros(1, 10), torch.zeros(1, 8, 3),
                                           dict(warmup=1, repetitions=2))
    for label in ("single", "ensemble"):
        assert raw[label].tolist() == [1., 3.]
        assert stats[label]["mean_ms"] == 2.


def test_disturbed_success_is_not_counted_as_detection():
    with Path("docs/robust-cpu/episodes.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["kind"] == "pulse" and r["method"] == "burst"]
    success = [r for r in rows if r["success"] == "True"]
    result = json.loads(Path("docs/robust-cpu/results.json").read_text())["conditions"]["pulse"]["burst"]
    assert result["holds"] == len(success) == 266
    assert result["alarm_ms"]["n"] == sum(r["alarm_ms"] != "" for r in rows) == 197
    assert sum(r["alarm_ms"] != "" for r in success) == 181
    assert sum(int(r["alarms"]) == 0 for r in success) == 67
