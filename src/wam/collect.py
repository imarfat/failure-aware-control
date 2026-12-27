"""Generate paired expert demonstrations. No learned policy is used."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from .config import load
from .disturbances import CONDITIONS, Event
from .expert import Expert
from .simulator import Fetch


def rollout(env, cfg, seed, kind):
    task, dist = cfg["task"], cfg["disturbance"]
    direction = env.reset(seed)
    event = Event.sample(dist, kind, seed, direction)
    policy = Expert()
    valid = True
    frames, grips, blocks, intended, applied, phases = [], [], [], [], [], []
    contacts, pixels = [], []
    centre = None
    for t in range(task["horizon"] + 1):
        if t == event.k:
            if np.any(event.delta):
                valid = env.shift(event.delta)
            centre = env.pixel()
        contacts.append(env.interval_contact or env.touching())
        pixels.append(env.pixel())
        grips.append(env.grip)
        blocks.append(env.block)
        if env.renderer is not None:
            image = env.frame()
            event.obscure(t, image, centre, dist["mask"])
            frames.append(image)
        if t == task["horizon"]:
            break
        command = policy(env.grip, env.block, env.goal)
        action = event.apply(t, command)
        phases.append(policy.phase)
        intended.append(command)
        applied.append(action)
        env.step(action)
    blocks = np.array(blocks)
    distance = np.linalg.norm(blocks[:, :2] - env.goal, axis=1)
    on_table = np.all(abs(blocks[:, :2] - [1.30, .75]) <= [.25, .35]) and np.all(blocks[:, 2] > .39)
    success = valid and on_table and np.all(distance[-task["hold"]:] <= task["tolerance"])
    result = dict(seed=seed, kind=kind, k=event.k, delta=event.delta, valid=valid,
                  success=bool(success), distance=distance, goal=env.goal, block=blocks,
                  grip=np.array(grips), intended=np.array(intended), applied=np.array(applied),
                  phase=np.array(phases), contact=np.array(contacts),
                  pixel=np.array(pixels), camera_lookat=env.camera.lookat.copy(),
                  camera_distance=env.camera.distance, fovy=env.m.vis.global_.fovy)
    if frames:
        result["rgb"] = np.stack(frames)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fetch.toml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--kinds", nargs="+", choices=CONDITIONS, default=["clean"])
    parser.add_argument("--physics-only", action="store_true")
    args = parser.parse_args()
    if args.start < 0 or args.count < 1 or len(set(args.kinds)) != len(args.kinds):
        parser.error("Use a nonnegative seed, positive count and distinct conditions")
    cfg = load(args.config)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(config=cfg, arguments=vars(args))
    (args.out / "manifest.json").write_text(json.dumps(manifest, default=str, indent=2))
    stats = {kind: Counter() for kind in args.kinds}
    with Fetch(cfg["task"], render=not args.physics_only) as env:
        for seed in range(args.start, args.start + args.count):
            if (seed - args.start) % 25 == 0:
                print(f"{args.out}  {seed - args.start}/{args.count} starts", flush=True)
            for kind in args.kinds:
                episode = rollout(env, cfg, seed, kind)
                path = args.out / f"{seed:06d}-{kind}.npz"
                np.savez_compressed(path, **episode)
                status = "success" if episode["success"] else "failure"
                stats[kind][status if episode["valid"] else "invalid"] += 1
    summary = json.dumps(stats, indent=2)
    (args.out / "summary.json").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
