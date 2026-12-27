"""Measure control performance, including vision and command dispatch time."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .policy import Controller, Policy, fingerprint, frozen_encoder
from .policy_rollout import CONDITIONS, rollout
from .simulator import Fetch
from .train_policy import runtime


def controllers(root, cfg, device, encoder, seed):
    methods = {}
    for h in (1, 8):
        ckpt = torch.load(root / f"s{seed}-h{h}" / "best.pt", map_location="cpu", weights_only=True)
        if (ckpt["encoder_sha256"], ckpt["seed"], ckpt["horizon"]) != (cfg["encoder_sha256"], seed, h):
            raise ValueError("Checkpoint does not match run")
        model = Policy(h)
        model.load_state_dict(ckpt["model"])
        model.to(device).eval().requires_grad_(False)
        for stride in ([1] if h == 1 else cfg["profile"]["intervals"]):
            name = "BC" if h == 1 else f"Chunk-{stride}"
            methods[name] = Controller(encoder, model, stride)
    return methods


def summary(rows):
    if not rows:
        return {"episodes": 0}
    times = np.stack([r["timing"] for r in rows])
    inference, render, physics, loop = times.transpose(2, 0, 1)
    return dict(episodes=len(rows), successes=sum(r["success"] for r in rows),
                success_pct=100 * np.mean([r["success"] for r in rows]),
                final_median_mm=np.median([r["final_mm"] for r in rows]),
                calls=rows[0]["calls"], encodes=rows[0]["encodes"],
                discarded=rows[0]["discarded"], inference_ms=inference.sum(1).mean(),
                tick_mean_ms=inference.mean(), tick_p95_ms=np.percentile(inference, 95),
                inference_misses=int((inference > 40).sum()), loop_misses=int((loop > 40).sum()),
                render_mean_ms=render.mean(), physics_mean_ms=physics.mean(),
                loop_p95_ms=np.percentile(loop, 95))


def aggregate(rows, names, seeds):
    invalid = {r["seed"] for r in rows if r["kind"] == "shift" and not r["valid"]}
    report = {"excluded_shift_seeds": sorted(invalid), "conditions": {}}
    for kind in CONDITIONS:
        by_method, scores = {}, {}
        for name in names:
            group = [r for r in rows if r["kind"] == kind and r["method"] == name
                     and not (kind == "shift" and r["seed"] in invalid)]
            stats = summary(group)
            stats["by_training_seed"] = {s: summary([r for r in group if r["fit_seed"] == s])
                                         for s in seeds}
            if kind == "shift":
                stats["contact_at_shift"] = summary([r for r in group if r["contact"]])
                stats["no_contact_at_shift"] = summary([r for r in group if not r["contact"]])
            by_method[name] = stats
            per_reset = {}
            for r in group:
                per_reset.setdefault(r["seed"], []).append(int(r["success"]))
            scores[name] = np.array([np.mean(per_reset[s]) for s in sorted(per_reset)])
        if len(scores["BC"]):
            rng = np.random.default_rng(42)
            for name in names:
                diff = 100 * (scores[name] - scores["BC"])
                boot = rng.choice(diff, (2000, len(diff)), replace=True).mean(1)
                by_method[name]["delta_vs_bc_pp"] = diff.mean()
                by_method[name]["interval95_pp"] = np.percentile(boot, [2.5, 97.5]).tolist()
        report["conditions"][kind] = by_method
    return report


def measure(root, cfg, out, device, encoder):
    profile = cfg["profile"]
    rows, budgets = [], []
    sim = cfg["simulation"]
    starts = range(5000, 5000 + profile["test_count"])
    with Fetch(sim["task"]) as env:
        for seed in profile["seeds"]:
            methods = controllers(root, cfg, device, encoder, seed)
            for ctl in methods.values():
                rollout(env, sim, ctl, 3999, "clean")
            for s in range(cfg["fit"]["validation_start"],
                           cfg["fit"]["validation_start"] + profile["validation_count"]):
                budgets.append(rollout(env, sim, methods["Chunk-1"], s, "clean")["timing"][:, 0].sum())
            for kind in CONDITIONS:
                for s in starts:
                    # Rotate order across starts to reduce systematic timing bias.
                    names = list(methods)
                    i = s % len(names)
                    for name in names[i:] + names[:i]:
                        run = rollout(env, sim, methods[name], s, kind, record=True)
                        run.update(method=name, fit_seed=seed)
                        path = f"{seed}-{s}-{kind}-{name}.npz"
                        np.savez_compressed(out / path, **run)
                        rows.append({k: run[k] for k in ("seed", "fit_seed", "kind", "method",
                                     "valid", "success", "final_mm", "calls", "encodes",
                                     "discarded", "contact", "timing", "k")} | {"file": path})
                    if (s + 1) % 10 == 0:
                        print(seed, kind, s - 4999, "/", len(starts), flush=True)
    stats = aggregate(rows, list(methods), profile["seeds"])
    stats["validation_budget_ms"] = float(np.mean(budgets))
    stats["device"] = device
    with (out / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[k for k in rows[0] if k != "timing"]
                                + ["inference_ms", "loop_p95_ms", "matched"], extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(r, inference_ms=r["timing"][:, 0].sum(),
                                 loop_p95_ms=np.percentile(r["timing"][:, 3], 95),
                                 matched=r["kind"] != "shift" or r["seed"] not in stats["excluded_shift_seeds"]))
    for kind, table in stats["conditions"].items():
        for name, result in table.items():
            if result["episodes"]:
                result["within_budget"] = bool(result["inference_ms"] <= stats["validation_budget_ms"]
                                               and result["tick_p95_ms"] <= 40)
                print(kind, name, result["successes"], "/", result["episodes"],
                      f"{result['tick_p95_ms']:.3f} ms p95")
    (out / "results.json").write_text(json.dumps(stats, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cpu-reference", action="store_true")
    args = parser.parse_args()
    info = runtime(args.cpu_reference)
    cfg = json.loads((args.run / "run.json").read_text())
    if cfg["runtime"]["device"] != info["device"]:
        raise ValueError("Use the device profile from training")
    if fingerprint(cfg["encoder"]) != cfg["encoder_sha256"]:
        raise ValueError("Frozen encoder changed")
    encoder = frozen_encoder(cfg["encoder"], info["device"])
    out = args.run / "evaluation"
    out.mkdir()
    (out / "manifest.json").write_text(json.dumps(dict(config=cfg["simulation"], runtime=info), indent=2))
    measure(args.run, cfg, out, info["device"], encoder)


if __name__ == "__main__":
    main()
