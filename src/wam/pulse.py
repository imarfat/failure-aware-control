"""One-command external force at the block centre. No pose edits."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import tomllib

import numpy as np

from .adaptive_setup import starts, write
from .config import load
from .disturbances import Event
from .simulator import Fetch


def protocol():
    cfg = tomllib.loads(Path("configs/recovery.toml").read_text())
    seen = set()
    for part in ("probe", "train", "holdout", "pilot", "test"):
        ids = starts(cfg, part)
        if not ids or ids.start < 14000 or seen.intersection(ids):
            raise ValueError(f"Overlapping or empty partition {part}")
        seen.update(ids)
    if not np.isfinite(cfg["force_n"]) or cfg["force_n"] <= 0:
        raise ValueError("Invalid pulse magnitude")
    return cfg


def schedule(dist, seed, direction, magnitude):
    event = Event.sample(dist, "shift", seed, direction)
    return event.k, magnitude * event.delta / dist["shift"]


def step(env, action, force, advance=None):
    """Apply a world-frame force through all substeps, then restore external loads."""
    load_xy = env.d.body("object0").xfrc_applied[:2]
    original = load_xy.copy()
    try:
        load_xy[:] += force
        (advance or env.step)(action)
    finally:
        load_xy[:] = original


def check_state(env, start, ticks):
    elapsed = env.d.time - start
    if (abs(elapsed - ticks * .04) > 1e-8 or not np.isfinite(env.d.qpos).all()
            or not np.isfinite(env.d.qvel).all() or np.any(env.d.warning.number)):
        raise RuntimeError("Unexpected simulator clock, state or solver warning")


def audit(root, previous):
    cfg, sim = protocol(), load()
    root.mkdir(parents=True)
    offsets = []
    with Fetch(sim["task"], render=False) as env:
        for seed in starts(cfg, "probe"):
            direction = env.reset(seed)
            k, force = schedule(sim["disturbance"], seed, direction, cfg["force_n"])
            start = env.d.time
            for t in range(k):
                env.step(np.array([0., 0., float(t < 4)]))
            before = env.block
            for j in range(8):
                if j == 0:
                    step(env, np.zeros(3), force)
                else:
                    env.step(np.zeros(3))
                if env.interval_contact:
                    raise RuntimeError("Free-slide probe encountered gripper contact")
            check_state(env, start, k + 8)
            offsets.append(float((env.block - before)[:2] @ (force / cfg["force_n"]) * 1000))
        result = dict(force_n=cfg["force_n"], command_ms=40, probe=cfg["probe"],
                      free_slide_mm=dict(median=float(np.median(offsets)), min=min(offsets),
                                         max=max(offsets)), offsets_mm=offsets)
        print("Free-slide displacement (mm)", result["free_slide_mm"], flush=True)
        if previous is not None:
            with (previous / "episodes.csv").open() as stream:
                rows = [r for r in csv.DictReader(stream) if r["kind"] == "shift"]
            invalid = [r for r in rows if r["valid"] == "False"]
            collisions = Counter()
            for row in invalid:
                f = "{fit}-{seed}-shift-{method}.npz".format(**row)
                with np.load(previous / "test" / f, allow_pickle=False) as rec:
                    env.reset(int(rec["seed"]))
                    for command in rec["applied"][:int(rec["k"])]:
                        env.step(command)
                    if env.shift(rec["delta"]):
                        raise RuntimeError(f"Unable to reproduce overlap in {f}")
                    bodies = set()
                    for contact in env.d.contact:
                        if env.block_geom in contact.geom and contact.dist < -1e-5:
                            other = next(g for g in contact.geom if g != env.block_geom)
                            body = env.m.body(env.m.geom_bodyid[other]).name
                            if body != "table0":
                                bodies.add(body)
                    collisions[" + ".join(sorted(bodies))] += 1
            result["legacy"] = dict(trials=len(rows), invalid=len(invalid),
                                    excluded=len({r["seed"] for r in invalid}),
                                    contact=sum(r["contact"] == "True" for r in invalid),
                                    colliding_bodies=dict(collisions))
            print(result["legacy"])
    write(root / "protocol.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    audit(args.out, args.previous)
