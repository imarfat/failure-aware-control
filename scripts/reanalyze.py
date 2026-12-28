"""Read archived runs and write corrected summaries only in a new directory."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from wam.adaptive_metrics import NAMES, episode, matched, summarize
from wam.adaptive_setup import read, starts, write
from wam.adaptive_trials import filename
from wam.dynamics import H, ensemble
from wam.efficient_report import NAMES as EFFICIENT
from wam.evaluate_dynamics import distance, load_ensemble, masks
from wam.policy import fingerprint
from wam.robust_report import score, trace
from wam.traces import validate_trace
from wam.train_policy import runtime


def check_archive(data, cfg, excluded):
    seeds = set(starts(cfg, "evaluation"))
    cut = (cfg["evaluation"]["intervention"]-1) // H * H
    horizon = cfg["simulation"]["task"]["horizon"]
    expected = {(s, t, "clean") for s in seeds for t in range(0, horizon-H+1, H)}
    expected.update((s, cut, "loss") for s in seeds)
    expected.update((s, cut, "shift") for s in seeds-set(excluded))
    keys = list(zip(data["seed"], data["start"], data["kind"], strict=True))
    if (len(keys) != len(expected) or set(keys) != expected or not set(excluded) <= seeds
            or len(excluded) != len(set(excluded))):
        raise ValueError("Incomplete or duplicated archived plans")
    for field, shape in {"state": (10,), "intended": (H, 3), "physical": (H, 2),
                         "contact": (H,)}.items():
        a = data[field]
        if a.shape != (len(keys), *shape) or not np.isfinite(a).all():
            raise ValueError(f"Invalid archived {field}")


@torch.inference_mode()
def compare(data, models):
    z, a = (torch.from_numpy(data[key]) for key in ("state", "intended"))
    errors = {"stationary": distance(data["state"][:, None, :2], data["physical"])}
    for label, nets in models.items():
        prediction = ensemble(nets, z, a)[0].numpy()
        errors[label] = distance(prediction[..., :2], data["physical"])
    result = {}
    for kind, mask in masks(data).items():
        ids = data["seed"][mask]
        if not len(ids):
            continue
        diff = (errors["gpu"]-errors["cpu"])[mask]
        by_seed = [float(diff[ids == s].mean()) for s in np.unique(ids)]
        boot = np.random.default_rng(42).choice(by_seed, (2000, len(by_seed))).mean(1)
        result[kind] = dict(plans=len(ids), resets=len(by_seed),
                            mean_mm={k: float(v[mask].mean()) for k, v in errors.items()},
                            gpu_minus_cpu_reset_mean_mm=float(np.mean(by_seed)),
                            paired_reset_ci95_mm=np.percentile(boot, [2.5, 97.5]).tolist())
    return result, errors


def dynamics(out):
    info = runtime(True)
    roots = {device: Path("runs/dynamics-" + device) for device in ("cpu", "gpu")}
    configs = {k: read(p / "run.json") for k, p in roots.items()}
    for key in ("encoder_sha256", "policy_sha256", "simulation", "evaluation", "seeds"):
        if configs["cpu"][key] != configs["gpu"][key]:
            raise ValueError(f"Different dynamics inputs for {key}")
    models = {}
    inputs = {}
    for label, p in roots.items():
        cfg = configs[label]
        if cfg["runtime"]["device"] != ("cuda" if label == "gpu" else "cpu"):
            raise ValueError("Training profiles swapped")
        models[label] = load_ensemble(p, cfg, "cpu")
        for path in [p/"run.json", p/"trials.npz", p/"invalid_shifts.json",
                     *(p/f"model-{seed}/best.pt" for seed in cfg["seeds"])]:
            inputs[str(path)] = fingerprint(path)
    results = {}
    with (out/"plans.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["archive", "seed", "start", "kind", "stationary_mm", "cpu_mm", "gpu_mm"])
        for archive, p in roots.items():
            with np.load(p/"trials.npz") as f:
                data = dict(f)
            excluded = read(p/"invalid_shifts.json")
            check_archive(data, configs[archive], excluded)
            groups, errors = compare(data, models)
            results[archive] = dict(excluded_shifts=excluded, groups=groups)
            for i, seed in enumerate(data["seed"]):
                writer.writerow([archive, seed, data["start"][i], data["kind"][i],
                                 *(float(errors[k][i].mean()) for k in ("stationary", "cpu", "gpu"))])
    write(out/"dynamics.json", dict(inference=info, inputs_sha256=inputs, archives=results))


def update_digest(digest, path):
    digest.update(f"{path.name} {fingerprint(path)}\n".encode())


def rescore(root, methods):
    cfg = read(root/"manifest.json")
    lock = read(root/"test.json")
    for key in ("manifest", "decision"):
        if fingerprint(root/f"{key}.json") != lock[key]:
            raise ValueError("Mismatch with archived experiment lock")
    old = read(root/"results.json")["conditions"]
    budget = read(root/"decision.json")["budget_ms"]
    rows = []
    digest = hashlib.sha256()
    for kind in ("loss", "shift"):
        for fit in cfg["fits"]:
            for seed in starts(cfg, "test"):
                for name in methods:
                    key = (fit, seed, kind, name)
                    path = root/"test"/filename(*key)
                    update_digest(digest, path)
                    with np.load(path) as f:
                        d = dict(f)
                    validate_trace(d, cfg["simulation"], expected=key)
                    rows.append(episode(d, cfg["simulation"], name))
    excluded = matched(rows)
    loss, shift = {}, {}
    for name in methods:
        group = [r for r in rows if r["method"] == name]
        stats = summarize([r for r in group if r["kind"] == "loss"], budget)
        fields = ("episodes", "successes", "recovered", "median_recovery_ms", "pre_event_alarms")
        loss[name] = {label: {k: v[k] for k in fields if k in v}
                      for label, v in (("historical", old["loss"][name]), ("corrected", stats))}
        valid = [r for r in group if r["kind"] == "shift" and r["valid"]]
        common = [r for r in valid if r["matched"]]
        shift[name] = {key: dict(n=len(g), holds=sum(r["success"] for r in g))
                       for key, g in (("individually_valid", valid), ("matched", common))}
    return dict(traces_sha256=digest.hexdigest(), historical_sha256=fingerprint(root/"results.json"),
                lock_sha256=fingerprint(root/"test.json"), loss=loss, shift=shift,
                excluded_shift_seeds=excluded)


def pulse(root):
    lock = read(root/"test-lock.json")
    for path, digest in (lock["hashes"] | lock["frozen"]).items():
        if fingerprint(path) != digest:
            raise ValueError(f"Changed frozen input {path}")
    settings = read(root/"test/settings.json")
    if settings["specs"] != lock["specs"] or settings["split"] != lock["spec"]["test"]:
        raise ValueError("Archived test partition differs from the frozen decision")
    sim = read(Path(lock["spec"]["source"])/"manifest.json")["simulation"]
    digest = hashlib.sha256()
    groups = {}
    for name, _, _, _, fits in lock["specs"]:
        rows = []
        for seed in starts(lock["spec"], "test"):
            for fit in fits:
                path = trace(root, name, fit, seed, True)
                update_digest(digest, path)
                with np.load(path) as f:
                    r = score(dict(f), sim["task"], sim["disturbance"])
                if (r["seed"], r["fit"], r["method"], r["kind"]) != (seed, fit, name, "pulse"):
                    raise ValueError(f"Wrong trial {path}")
                rows.append(r)
        groups[name] = dict(n=len(rows), holds=sum(r["success"] for r in rows),
                            immediate=sum(r["recovery_ms"] == 0 for r in rows),
                            timely=sum(r["alarm_ms"] is not None for r in rows),
                            timely_and_hold=sum(r["alarm_ms"] is not None and r["success"] for r in rows),
                            no_alarm_and_hold=sum(not r["alarms"] and r["success"] for r in rows))
    return dict(traces_sha256=digest.hexdigest(), lock_sha256=fingerprint(root/"test-lock.json"), groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    dynamics(out)
    write(out/"pulse.json", pulse(Path("runs/robust-cpu")))
    for name, folder, methods in (("adaptive", "adaptive-cpu-full", NAMES),
                                  ("efficient", "efficient-full", EFFICIENT)):
        write(out/f"{name}.json", rescore(Path("runs")/folder, methods))
