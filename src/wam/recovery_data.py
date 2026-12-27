"""Branch expert demonstrations from failed closed-loop pushes on training resets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .adaptive_setup import load_models, read, starts, write
from .efficient_setup import residual, settings
from .policy import fingerprint
from .policy_rollout import rollout
from .pulse import check_state, protocol, schedule, step
from .simulator import Fetch
from .expert import Expert
from .train_policy import runtime


class Push(Fetch):
    """The disturbance is applied after command k is chosen, before observation k+1."""
    def __init__(self, sim, render=True):
        super().__init__(sim["task"], render=render)
        self.dist = sim["disturbance"]
        self.force_n = 0.

    def reset(self, seed):
        direction = super().reset(seed)
        self.k, self.force = schedule(self.dist, seed, direction, self.force_n)
        self.tick, self.begin = 0, self.d.time
        return direction

    def step(self, action):
        if self.tick == self.k and self.force_n:
            step(self, action, self.force, advance=super().step)
        else:
            super().step(action)
        self.tick += 1
        check_state(self, self.begin, self.tick)


def execute(env, cfg, ctl, seed, pulse):
    env.force_n = cfg["experiment"]["force_n"] if pulse else 0.
    # A clean observation stream prevents the legacy position edit and image mask.
    row = rollout(env, cfg["simulation"], ctl, seed, "clean", record=True)
    if env.k != row["k"] or env.tick != env.task["horizon"]:
        raise RuntimeError("Intervention clock mismatch")
    k = env.k
    axis = env.force / env.force_n if pulse else np.zeros(2)
    row.update(kind="pulse" if pulse else "clean", force=env.force.copy(),
               lateral_mm=float((row["block"][k+4, :2] - row["block"][k, :2]) @ axis * 1000))
    if hasattr(ctl, "ticks"):
        row["alarm"] = np.array([t.alarm for t in ctl.ticks])
        row["age"] = np.array([t.age for t in ctl.ticks])
    return row


def dense(base, models, cfg, fit):
    rule = cfg["rule"]
    return residual(base, models, cfg, "Single", rule["limits_mm"][str(fit)], rule["threshold"])


def handoff(row):
    """First post-pulse plan renewal actually reached by the source controller."""
    start = row["k"] + 1
    renew = (row["age"] == 8) | (row["alarm"] != 0)
    return start + int(np.flatnonzero(renew[start:])[0])


def correct(env, row, at):
    """Reproduce the prefix with the recorded commands and unchanged physical pulse."""
    env.reset(row["seed"])
    for command in row["applied"][:at]:
        env.step(command)
    for actual, expected in ((env.block, row["block"][at]), (env.grip, row["grip"][at]),
                             (env.goal, row["goal"]), (env.force, row["force"])):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(env.frame(), row["rgb"][at])
    expert = Expert()
    # Frame zero supplies velocity context only. Labels start at frame one.
    frames = list(row["rgb"][at-1:at+1])
    grips = list(row["grip"][at-1:at+1])
    blocks, labels = list(row["block"][:at+1]), []
    for _ in range(at, env.task["horizon"]):
        command = expert(env.grip, env.block, env.goal)
        labels.append(command)
        env.step(command)
        frames.append(env.frame())
        grips.append(env.grip)
        blocks.append(env.block)
    blocks = np.array(blocks)
    distance = np.linalg.norm(blocks[:, :2] - env.goal, axis=1)
    on_table = np.all(abs(blocks[:, :2] - [1.30, .75]) <= [.25, .35]) and np.all(blocks[:, 2] > .39)
    success = on_table and np.all(distance[-env.task["hold"]:] <= env.task["tolerance"])
    return dict(rgb=np.array(frames), grip=np.array(grips), intended=np.array(labels),
                goal=env.goal, block=blocks[at-1:], success=bool(success), at=at)


def save(path, **data):
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)


def source_config(root):
    cfg = settings("full")
    spec = protocol()
    probe = read(root / "protocol.json")
    if probe["force_n"] != spec["force_n"] or probe["probe"] != spec["probe"]:
        raise ValueError("Protocol differs from the free-slide probe")
    cfg = {k: cfg[k] for k in ("simulation", "policies", "dynamics", "hashes", "fits",
                               "single_index", "forward_seed", "ages")}
    if cfg["forward_seed"] != spec["forward_seed"]:
        raise ValueError("Forward model differs from the reference")
    decision = read("docs/efficient-cpu/decision.json")
    cfg.update(experiment=spec, rule={k: decision[k] for k in ("threshold", "limits_mm")},
               protocol_sha256=fingerprint(root / "protocol.json"))
    return cfg


def collect_part(args):
    root, cfg, index, workers = args
    runtime(True)
    bases, models = load_models(cfg, "cpu")
    controls = {fit: dense(base, models, cfg, fit) for fit, base in bases.items()}
    with Push(cfg["simulation"]) as env:
        for split in ("train", "holdout"):
            seeds = starts(cfg["experiment"], split)
            for i in range(index, len(seeds), workers):
                seed = seeds[i]
                fit = cfg["fits"][i % len(cfg["fits"])]
                path = root / split / f"{seed}.npz"
                if path.exists():
                    continue
                row = execute(env, cfg, controls[fit], seed, True)
                data = dict(seed=seed, fit=fit, k=row["k"], force=row["force"],
                            source_success=row["success"], source_final_mm=row["final_mm"],
                            applied=row["applied"], source_block=row["block"], source_grip=row["grip"],
                            age=row["age"], alarm=row["alarm"], success=False)
                if not row["success"]:
                    data.update(correct(env, row, handoff(row)))
                save(path, **data)
                if index == 0 and i % (workers * 5) == 0:
                    print("Collected", split, seed, flush=True)


def collect(root, workers):
    cfg = source_config(root)
    manifest = root / "manifest.json"
    if manifest.exists() and read(manifest) != cfg:
        raise ValueError("Collection configuration changed")
    if not manifest.exists():
        write(manifest, cfg)
    for split in ("train", "holdout"):
        (root / split).mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        list(pool.map(collect_part, [(root, cfg, i, workers) for i in range(workers)]))
    summary = {}
    for split in ("train", "holdout"):
        failures, accepted, labels = 0, 0, 0
        seeds = starts(cfg["experiment"], split)
        for seed in seeds:
            with np.load(root / split / f"{seed}.npz") as r:
                failures += int(not r["source_success"])
                if r["success"]:
                    accepted += 1
                    labels += len(r["intended"])
        summary[split] = dict(episodes=len(seeds), failures=failures, corrected=accepted, labels=labels)
    write(root / "collection.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    collect(args.run, args.workers)
