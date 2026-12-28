"""Query the scripted expert on learner states, then switch to an expert suffix."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from .experiment import freeze_inputs, read_record, save_record
from .evaluate_recovery import groups
from .expert import Expert
from .policy import features, fingerprint
from .recovery_data import Push
from .robust_diagnosis import held, settings
from .robust_policy import load_chunk
from .train_policy import runtime


@torch.inference_mode()
def state(encoder, image, grip):
    x = torch.from_numpy(image).permute(2, 0, 1).float().div_(255)
    return torch.cat((encoder(x[None])[0], torch.as_tensor(grip, dtype=torch.float32)))


def synchronize(teacher, grip, block, goal):
    """Recognize a learner descent missed by the expert's alignment transition."""
    delta = goal - block[:2]
    distance = np.linalg.norm(delta)
    if teacher.phase not in ("align", "lift") or grip[2] >= .49 or distance <= .019:
        return
    direction = delta / distance
    offset = grip[:2] - block[:2]
    along = direction @ offset
    if -.085 < along < -.012 and np.linalg.norm(offset - along*direction) < .020:
        teacher.phase = "down"


@torch.inference_mode()
def collect(env, encoder, policy, seed, pulse, initial, sync, expert_only=False):
    env.force_n = 50. if pulse else 0.
    env.reset(seed)
    goal = torch.tensor(env.goal, dtype=torch.float32)
    teacher = Expert()
    rng = np.random.default_rng([seed, 81])
    switch = int(rng.integers(env.k + 1 if pulse else 4, 44))
    states, labels, phases, blocks = [], [], [], [env.block]
    for t in range(env.task["horizon"]):
        q = state(encoder, env.frame(), env.grip)
        prev = states[-1] if states else q
        states.append(q)
        if sync and 0 < t <= switch:
            synchronize(teacher, env.grip, env.block, env.goal)
        label = teacher(env.grip, env.block, env.goal)
        labels.append(label)
        phases.append(teacher.phase)
        if expert_only or t >= switch:
            command = label
        elif initial:
            command = policy(features(q, prev, goal)[None])[0, 0].numpy()
        else:
            command = policy.plan(q, prev, states[max(0,t-4)], goal)[0].numpy()
        env.step(command)
        blocks.append(env.block)
    return dict(seed=seed, pulse=pulse, k=env.k, switch=switch, q=torch.stack(states).numpy(),
                goal=env.goal, teacher=np.array(labels), phase=np.array(phases),
                held=held(blocks, env.goal, env.task))


def worker(args):
    root, spec, cfg, iteration, index, workers, sync, expert_only = args
    runtime(True)
    folder = Path(spec["source"]) / "policies-cpu"
    base = groups(cfg, folder)
    encoder = base[42]["Recovery-Continuous"].encoder
    count = spec["episodes_per_round"]
    fits = spec["seeds"]
    policies = {s: base[s]["Recovery-Continuous"].policy if iteration == 1 or expert_only else
                load_chunk(root / f"r{iteration-1}/aligned-{s}.pt") for s in fits}
    with Push(cfg["simulation"]) as env:
        for i in range(index, count, workers):
            seed = spec["train_start"] + (iteration-1)*count + i
            fit = fits[i % len(fits)]
            path = root / f"r{iteration}/samples/{seed}.npz"
            lock = path.parent.parent/"collection.json"
            if path.exists():
                read_record(path, lock)
            else:
                row = collect(env, encoder, policies[fit], seed, bool(i % 2), iteration == 1, sync, expert_only)
                save_record(path, lock, **row, fit=fit)


def collection_inputs(root, iteration, spec, cfg, sync, expert_only):
    if not 1 <= iteration <= spec["rounds"]:
        raise ValueError("Invalid collection round")
    source = Path(spec["source"]) / "policies-cpu"
    parents = {str(s): fingerprint(source / f"s{s}-h8/best.pt" if iteration == 1 or expert_only else
                                   root / f"r{iteration-1}/aligned-{s}.pt") for s in spec["seeds"]}
    metadata = dict(spec=spec, parents=parents, round=iteration, hashes=cfg["hashes"],
                    manifest=fingerprint(Path(spec["source"])/"manifest.json"))
    if expert_only:
        metadata.update(parents={}, expert_only=True)
    if sync:
        metadata["synchronize"] = True
    return metadata


def run(root, iteration, workers, sync, expert_only):
    spec, cfg = settings()
    metadata = collection_inputs(root, iteration, spec, cfg, sync, expert_only)
    dest = root / f"r{iteration}"
    (dest / "samples").mkdir(parents=True, exist_ok=True)
    freeze_inputs(dest/"collection.json", metadata, create=not any((dest/"samples").glob("*.npz")))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        list(pool.map(worker, [(root, spec, cfg, iteration, i, workers, sync, expert_only) for i in range(workers)]))
    print("Completed round", iteration, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument("--sync", action="store_true")
    cohort.add_argument("--expert-only", action="store_true")
    a = parser.parse_args()
    run(a.root, a.round, a.workers, a.sync, a.expert_only)
