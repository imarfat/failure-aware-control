"""Privileged reference performance and counterfactual diagnoses on archived trials."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import tomllib

import numpy as np
import torch

from .adaptive_setup import read, starts, write
from .adaptive_trials import filename
from .expert import Expert
from .policy import features
from .recovery_data import Push
from .train_policy import runtime


def settings():
    spec = tomllib.loads(Path("configs/robust.toml").read_text())
    source = Path(spec["source"])
    cfg = read(source / "manifest.json")
    ids = set(range(19000))
    parts = dict(train=dict(start=spec["train_start"], count=spec["episodes_per_round"]*spec["rounds"]),
                 validation=spec["validation"], test=spec["test"])
    for name in parts:
        seeds = starts(parts, name)
        if not seeds or seeds.start < 0 or ids.intersection(seeds):
            raise ValueError(f"Bad reset partition {name}")
        ids.update(seeds)
    if cfg["experiment"]["force_n"] != 50 or spec["seeds"] != cfg["fits"]:
        raise ValueError("Unexpected force or fit seeds")
    return spec, cfg


def held(blocks, goal, task):
    b = np.asarray(blocks)
    dist = np.linalg.norm(b[-task["hold"]:, :2] - goal, axis=1)
    return bool(len(dist) == task["hold"] and np.all(dist <= task["tolerance"]) and
                np.all(abs(b[:, :2] - [1.30, .75]) <= [.25, .35]) and np.all(b[:, 2] > .39))


def expert_trial(env, seed, force):
    env.force_n = force
    env.reset(seed)
    expert = Expert()
    blocks = [env.block]
    for _ in range(env.task["horizon"]):
        env.step(expert(env.grip, env.block, env.goal))
        blocks.append(env.block)
    return held(blocks, env.goal, env.task)


def ceiling(root, cfg):
    root.mkdir(parents=True)
    seeds = starts(cfg["experiment"], "test")
    result = {}
    with Push(cfg["simulation"], render=False) as env:
        for kind, force in (("clean", 0.), ("pulse", 50.)):
            failed = [s for s in seeds if not expert_trial(env, s, force)]
            result[kind] = dict(n=len(seeds), holds=len(seeds)-len(failed), failed=failed)
            print(kind, result[kind], flush=True)
    write(root / "expert.json", result)


def classify(oracle, extra, contacts, k):
    """Priority attribution. Sensor and horizon counterfactuals can overlap."""
    if oracle:
        return "perception-sensitive"
    if extra:
        return "insufficient time"
    if not any(contacts):
        return "incorrect approach"
    if any(contacts[:k+1]) and not any(contacts[k+1:]):
        return "lost contact"
    return "ineffective correction"


@torch.inference_mode()
def diagnose_part(args):
    from .evaluate_recovery import groups

    cfg, folder, seeds = args
    controllers = groups(cfg, folder)
    rows = []
    with Push(cfg["simulation"]) as env:
        env.force_n = 50.
        for seed in seeds:
            for fit, group in controllers.items():
                policy = group["Recovery-Continuous"]
                with np.load(folder / "test" / filename(fit, seed, "pulse", "Recovery-Continuous")) as d:
                    success = bool(d["success"])
                    k = int(d["k"])
                    env.reset(seed)
                    goal = torch.tensor(env.goal, dtype=torch.float32)
                    prev, blocks = None, [env.block]
                    for _ in range(50):
                        q = torch.tensor(np.r_[env.block[:2], env.grip], dtype=torch.float32)
                        x = features(q, q if prev is None else prev, goal)
                        env.step(policy.policy(x[None])[0, 0].numpy())
                        prev = q
                        blocks.append(env.block)
                    oracle = held(blocks, env.goal, env.task)
                    if success:
                        rows.append(dict(seed=seed, fit=fit, success=True, oracle=oracle))
                        continue
                    env.reset(seed)
                    contacts = []
                    blocks = d["block"]
                    for t, action in enumerate(d["applied"]):
                        env.step(action)
                        np.testing.assert_allclose(env.block, blocks[t+1], rtol=0, atol=1e-8)
                        contacts.append(env.interval_contact)
                    image = torch.from_numpy(d["rgb"][:-1]).permute(0, 3, 1, 2).float()/255
                    estimate = policy.encoder(image).numpy()
                    errors = 1000*np.linalg.norm(estimate-blocks[:-1, :2], axis=1)
                    policy.reset()
                    policy.act(49, d["rgb"][49], d["grip"][49], env.goal)
                    extended = list(blocks)
                    for t in range(50, 65):
                        env.step(policy.act(t, env.frame(), env.grip, env.goal))
                        extended.append(env.block)
                    extra = held(extended, env.goal, env.task)
                    rows.append(dict(seed=seed, fit=fit, success=False, oracle=oracle, extra=extra,
                                     no_touch=not any(contacts), lost=any(contacts[:k+1]) and not any(contacts[k+1:]),
                                     peak_mm=float(errors.max()), median_mm=float(np.median(errors)),
                                     category=classify(oracle, extra, contacts, k)))
    return rows


def diagnose(root, spec, cfg, workers):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    seeds = starts(cfg["experiment"], "test")
    folder = Path(spec["source"]) / "policies-cpu"
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        parts = pool.map(diagnose_part, [(cfg, folder, seeds[i::workers]) for i in range(workers)])
        rows = [r for part in parts for r in part]
    failures = [r for r in rows if not r["success"]]
    result = dict(episodes=len(rows), failures=len(failures), oracle_holds=sum(r["oracle"] for r in rows),
                  oracle_regressions=sum(r["success"] and not r["oracle"] for r in rows),
                  categories=dict(Counter(r["category"] for r in failures)),
                  flags={f: sum(r[f] for r in failures) for f in ("oracle", "extra", "no_touch", "lost")},
                  median_of_medians_mm=float(np.median([r["median_mm"] for r in failures])))
    with (root / "diagnosis.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(failures[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(result)
    write(root / "diagnosis.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("stage", choices=("expert", "diagnose"))
    args = parser.parse_args()
    spec, cfg = settings()
    if args.stage == "expert":
        ceiling(args.root, cfg)
    else:
        diagnose(args.root, spec, cfg, args.workers)
