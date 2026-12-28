"""Measure eight-step prediction quality, disagreement and batch-one latency."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .dynamics import ForwardModel, H, ensemble
from .dynamics_trials import verify_files
from .train_policy import runtime


def distance(x, y):
    return 1000 * np.linalg.norm(x - y, axis=-1)


def ranks(x):
    _, inverse, count = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(count) - (count - 1) / 2)[inverse]


def association(spread, error):
    if len(error) < 4 or np.ptp(spread) == 0 or np.ptp(error) == 0:
        return dict(rho=None, quartile_error_mm=[])
    groups = np.array_split(np.argsort(spread), 4)
    return dict(rho=float(np.corrcoef(ranks(spread), ranks(error))[0, 1]),
                quartile_error_mm=[float(error[i].mean()) for i in groups])


def masks(d):
    clean = d["kind"] == "clean"
    contact = d["contact"].any(1)
    groups = dict(clean=clean, contact=clean & contact, free=clean & ~contact)
    for name in ("shift", "loss"):
        flagged = d["kind"] == name
        pairs = set(zip(d["seed"][flagged], d["start"][flagged]))
        groups[name] = flagged
        groups[name + "_control"] = clean & np.array([
            (s, t) in pairs for s, t in zip(d["seed"], d["start"])])
    return groups


def measurements(d):
    block = d["forecast"][..., :2]
    return dict(physical=distance(block, d["physical"]),
                stationary=distance(d["state"][:, None, :2], d["physical"]),
                encoded=distance(block, d["observed"][..., :2]),
                gripper=distance(d["forecast"][..., 2:], d["observed"][..., 2:]),
                disagreement=d["spread"] * 1000,
                known_actions=distance(d["oracle"][..., :2], d["physical"]))


def summarize(d):
    values = measurements(d)
    report = {}
    for group, mask in masks(d).items():
        if not mask.any():
            raise ValueError(f"No data for {group}")
        errors = values["physical"][mask]
        baseline = values["stationary"][mask]
        stats = {k + "_mm": x[mask].mean(0).tolist() for k, x in values.items()}
        stats.update(plans=int(mask.sum()), starts=int(len(np.unique(d["seed"][mask]))),
                     mean_mm=float(errors.mean()), baseline_mean_mm=float(baseline.mean()),
                     p95_mm=np.percentile(errors, 95, axis=0).tolist(),
                     median_mm=np.median(errors, axis=0).tolist(),
                     members_mm=distance(d["members"][:, mask, :, :2],
                                         d["physical"][mask]).mean((1, 2)).tolist(),
                     by_age=[association(u, e) for u, e in
                             zip(values["disagreement"][mask].T, errors.T)])
        # Keep all windows from one start together when resampling.
        ids = d["seed"][mask]
        gains = np.array([(baseline - errors)[ids == s].mean() for s in np.unique(ids)])
        samples = np.random.default_rng(42).choice(gains, (2000, len(gains))).mean(1)
        stats["gain_per_start_ci95_mm"] = np.percentile(samples, [2.5, 97.5]).tolist()
        if group == "clean":
            frames = mask[:, None] & d["contact"]
            stats["contact_frames"] = dict(
                count=int(frames.sum()),
                **{k + "_mm": float(x[frames].mean()) for k, x in values.items()})
        report[group] = stats
    return report


@torch.inference_mode()
def latency(models, z, a, cfg):
    """Measure forecast generation with device-resident inputs and outputs."""
    cuda = z.is_cuda
    stats, raw = {}, {}
    for label, fn in (("single", models[0]), ("ensemble", lambda x, y: ensemble(models, x, y))):
        samples = []
        for i in range(cfg["warmup"] + cfg["repetitions"]):
            j = i % len(z)
            state, actions = z[j:j + 1], a[j:j + 1]
            if cuda:
                torch.cuda.synchronize()
            tic = perf_counter_ns()
            fn(state, actions)
            if cuda:
                torch.cuda.synchronize()
            if i >= cfg["warmup"]:
                samples.append((perf_counter_ns() - tic) / 1e6)
        raw[label] = np.asarray(samples)
        stats[label] = dict(mean_ms=float(np.mean(samples)), median_ms=float(np.median(samples)),
                            p95_ms=float(np.percentile(samples, 95)), n=len(samples))
    return stats, raw


def save_rows(d, path):
    values = measurements(d)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "kind", "start", "age", "contact", "pred_x_m", "pred_y_m",
                         "true_x_m", "true_y_m", *[name + "_mm" for name in values]])
        for i, seed in enumerate(d["seed"]):
            for j in range(H):
                writer.writerow([seed, d["kind"][i], d["start"][i], j + 1, d["contact"][i, j],
                                 *d["forecast"][i, j, :2], *d["physical"][i, j],
                                 *[x[i, j] for x in values.values()]])


def load_ensemble(root, cfg, device):
    verify_files(cfg)
    models = []
    for seed in cfg["seeds"]:
        ck = torch.load(root / f"model-{seed}/best.pt", map_location="cpu", weights_only=True)
        if ck["seed"] != seed or ck["encoder_sha256"] != cfg["encoder_sha256"]:
            raise ValueError("Incompatible checkpoint")
        model = ForwardModel()
        model.load_state_dict(ck["model"])
        models.append(model.to(device).eval())
    return models


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cpu-reference", action="store_true")
    args = parser.parse_args()
    root = args.run
    for name in ("results.json", "forecasts.npz", "forecasts.csv", "latency-ms.npz"):
        if (root/name).exists():
            parser.error(f"Refusing to overwrite {root/name}. Use a fresh run directory.")
    device = runtime(args.cpu_reference)["device"]
    cfg = json.loads((root / "run.json").read_text())
    if device != cfg["runtime"]["device"]:
        raise ValueError("Select the original training profile")
    models = load_ensemble(root, cfg, device)
    with np.load(root / "trials.npz") as archive:
        d = dict(archive)
    z = torch.from_numpy(d["state"]).to(device)
    a = torch.from_numpy(d["intended"]).to(device)
    mean, spread, members = ensemble(models, z, a)
    # Counterfactual diagnostic only. Main scores use the intended plan.
    oracle, _, _ = ensemble(models, z, torch.from_numpy(d["applied"]).to(device))
    d.update(forecast=mean.cpu().numpy(), spread=spread.cpu().numpy(),
             members=members.cpu().numpy(), oracle=oracle.cpu().numpy())
    groups = summarize(d)
    clean = torch.as_tensor(d["kind"] == "clean", device=device)
    cost, samples = latency(models, z[clean], a[clean], cfg["evaluation"])
    np.savez_compressed(root / "latency-ms.npz", **samples)
    result = dict(runtime=cfg["runtime"], groups=groups, latency=cost,
                  excluded_shifts=json.loads((root / "invalid_shifts.json").read_text()))
    (root / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    np.savez_compressed(root / "forecasts.npz", **d)
    save_rows(d, root / "forecasts.csv")
    for name, g in groups.items():
        print(f"{name:15} n={g['plans']:3} mean {g['mean_mm']:.2f} mm, "
              f"stationary {g['baseline_mean_mm']:.2f} mm, endpoint {g['physical_mm'][-1]:.2f} mm")
    print(cost)


if __name__ == "__main__":
    main()
