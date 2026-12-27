"""Compare the two input histories on identical expert validation observations."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .adaptive_setup import load_models, starts, write
from .aggregate import state
from .expert import Expert
from .recovery_data import Push
from .robust_diagnosis import settings
from .robust_policy import load_chunk
from .train_policy import runtime


@torch.inference_mode()
def compare(root):
    runtime(True)
    spec, cfg = settings()
    encoder = load_models(cfg, "cpu")[0][42]["Chunk-1"].encoder
    nets = {v: [load_chunk(root / f"r3/{v}-{s}.pt") for s in spec["seeds"]]
            for v in ("aligned", "history")}
    records = []
    with Push(cfg["simulation"]) as env:
        for i in starts(spec, "validation"):
            for pulse in (False, True):
                env.force_n = 50. if pulse else 0.
                env.reset(i)
                expert = Expert()
                goal = torch.tensor(env.goal, dtype=torch.float32)
                states = []
                for t in range(env.task["horizon"]):
                    q = state(encoder, env.frame(), env.grip)
                    states.append(q)
                    label = expert(env.grip, env.block, env.goal)
                    errors = {v: float(np.mean([np.abs(model.plan(
                        q, states[max(t-1, 0)], states[max(t-4, 0)], goal)[0].numpy()-label).mean()
                        for model in models])) for v, models in nets.items()}
                    records.append(dict(approach=expert.phase != "push", contact=env.interval_contact,
                                        pushing=expert.phase == "push" and np.any(label),
                                        recovery=pulse and env.k < t <= env.k+8, **errors))
                    env.step(label)
    stats = {}
    for key in ("approach", "contact", "pushing", "recovery"):
        subset = [r for r in records if r[key]]
        stats[key] = dict(n=len(subset), **{v: float(np.mean([r[v] for r in subset])) for v in nets})
    print(stats)
    write(root / "history-errors.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    compare(parser.parse_args().root)
