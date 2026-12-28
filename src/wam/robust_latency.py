"""One-thread replay of each controller's own recorded inputs on matched resets."""
from pathlib import Path
import argparse

import numpy as np

from .adaptive_latency import replay
from .adaptive_setup import write
from .robust_diagnosis import settings
from .robust_trials import build, verify_trials
from .experiment import read_record
from .train_policy import runtime


def measure(root, sources, output, count=12):
    runtime(True)
    spec_cfg, cfg = settings()
    index, specs = {}, []
    for folder in sources:
        split = "test" if folder == "test" else "validation"
        args = verify_trials(root, folder, spec_cfg, cfg, split)
        for spec in args["specs"]:
            index[spec[0]] = root / folder
            specs.append(spec)
    groups = build(root, cfg, specs)
    start = args["split"]["start"]
    summary, raw = {}, {}
    for pulse, kind in enumerate(("clean", "pulse")):
        values = {n: [] for n in index}
        for fit in cfg["fits"]:
            names = [name for s, name in groups if s == fit]
            if not names:
                continue
            for seed in range(start, start+count):
                offset = (seed+fit) % len(names)
                for name in names[offset:] + names[:offset]:
                    policy = groups[fit, name]
                    path = index[name] / f"{name}-{fit}-{seed}-{pulse}.npz"
                    r = read_record(path, index[name]/"settings.json")
                    data = {k: r[k] for k in ("rgb", "grip", "goal")}
                    if seed == start:
                        replay(policy, data)
                    ticks, calls = replay(policy, data)
                    if calls != int(r["calls"]):
                        raise ValueError("Deployment replay mismatch")
                    values[name].append(ticks)
        summary[kind] = {}
        for name, ticks in values.items():
            a = np.array(ticks)
            raw[f"{kind}-{name}"] = a
            summary[kind][name] = dict(n=len(ticks), episode_ms=float(a.sum(1).mean()),
                                       p95_ms=float(np.percentile(a, 95)), misses=int((a > 40).sum()))
            print(kind, name, round(a.sum(1).mean(), 2), flush=True)
    np.savez_compressed(root / f"{output}.npz", **raw)
    write(root / f"{output}.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.pilot:
        measure(args.root, ["v3", "adaptive"], "pilot-latency", 6)
    else:
        measure(args.root, ["test"], "latency")
