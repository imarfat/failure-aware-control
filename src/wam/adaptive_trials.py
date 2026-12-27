"""Record closed-loop tests after freezing all calibration and validation choices."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .adaptive import Tick
from .adaptive_setup import check_splits, load_models, methods, read, starts, write
from .policy import fingerprint
from .policy_rollout import CONDITIONS, rollout
from .simulator import Fetch
from .train_policy import runtime


def filename(fit, seed, kind, name):
    return f"{fit}-{seed}-{kind}-{name}.npz"


def freeze(root, workers):
    cfg = read(root / "manifest.json")
    check_splits(cfg)
    decision = read(root / "decision.json")
    identity = dict(manifest=fingerprint(root / "manifest.json"),
                    decision=fingerprint(root / "decision.json"), workers=workers)
    lock = root / "test.json"
    if lock.exists():
        if read(lock) != identity:
            raise ValueError("Test configuration changed. Use a separate run.")
    else:
        write(lock, identity)
    (root / "test").mkdir(exist_ok=True)
    return cfg, decision


def record(env, cfg, out, fit, seed, kind, name, ctl):
    path = out / filename(fit, seed, kind, name)
    if path.exists():
        return
    row = rollout(env, cfg["simulation"], ctl, seed, kind, record=True)
    if hasattr(ctl, "ticks"):
        for key in Tick._fields:
            if key != "discarded":
                # Missing observations on skipped ticks must remain numeric in NPZ.
                values = [getattr(t, key) for t in ctl.ticks]
                row[key] = np.asarray(values, dtype=float if None in values else None)
        row["dropped"] = np.asarray([t.discarded for t in ctl.ticks])
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **row, fit=fit, method=name)
    tmp.replace(path)


def reference_controls(cfg, decision, device):
    return methods(*load_models(cfg, device), decision)


def run_partition(args):
    root, cfg, decision, index, workers, builder = args
    device = runtime(cfg["runtime"]["device"] == "cpu")["device"]
    controls = builder(cfg, decision, device)
    with Fetch(cfg["simulation"]["task"]) as env:
        for fit, group in controls.items():
            for ctl in group.values():
                rollout(env, cfg["simulation"], ctl, cfg["warmup"], "clean")
            names = list(group)
            for seed in starts(cfg, "test")[index::workers]:
                for j, kind in enumerate(CONDITIONS):
                    offset = (seed + fit + j) % len(names)
                    for name in names[offset:] + names[:offset]:
                        record(env, cfg, root / "test", fit, seed, kind, name, group[name])
                if index == 0:
                    print("Recorded reset", seed, "policy seed", fit, flush=True)


def run(root, workers, builder=reference_controls):
    if workers < 1:
        raise ValueError("At least one worker required")
    if workers > 1 and read(root / "manifest.json")["runtime"]["device"] != "cpu":
        raise ValueError("Use a single worker for CUDA")
    cfg, decision = freeze(root, workers)
    args = [(root, cfg, decision, i, workers, builder) for i in range(workers)]
    if workers == 1:
        run_partition(args[0])
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            list(pool.map(run_partition, args))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.run, args.workers)
