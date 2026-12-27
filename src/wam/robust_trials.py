"""Validation and paired testing with fixed-duration physical pulses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from .adaptive_setup import load_models, read, starts, write
from .aggregate import state
from .recovery_data import Push, execute, save
from .robust_diagnosis import settings
from .robust_policy import load_chunk
from .train_policy import runtime


class Control:
    """Lazy visual features. All plans use consecutive state estimates at renewal."""
    def __init__(self, encoder, policy, interval, model=None, limits=None, burst=0):
        self.encoder, self.policy, self.interval = encoder, policy, interval
        self.model, self.limits = model, limits
        self.burst = burst
        self.device = torch.device("cpu")
        self.reset()

    def reset(self):
        self.calls = self.encodes = self.discarded = 0
        self.start = None
        self.until = 0
        self.frames, self.states = {}, {}
        self.alarms, self.ages = [], []

    def observation(self, t):
        t = max(t, 0)
        if t not in self.states:
            self.states[t] = state(self.encoder, *self.frames[t])
            self.encodes += 1
        return self.states[t]

    @torch.inference_mode()
    def act(self, t, rgb, grip, goal):
        self.frames[t] = (rgb, grip)
        self.frames.pop(t-5, None)
        self.states.pop(t-5, None)
        age = t-self.start if self.start is not None else 0
        renewal = age == self.interval or self.start is None or t <= self.until
        alarm = False
        if self.model is not None and not renewal:
            q = self.observation(t)
            error = float(torch.linalg.vector_norm(q[:2]-self.forecast[age-1]))
            alarm = age >= (1 if self.burst else 2) and error > self.limits[age-1]
            if alarm and self.burst:
                self.until = t + self.burst
        self.alarms.append(alarm)
        self.ages.append(age)
        if renewal or alarm:
            q, prev = self.observation(t), self.observation(t-1)
            past = self.observation(t-4) if self.policy.variant == "history" else prev
            plan = self.policy.plan(q, prev, past, torch.as_tensor(goal, dtype=torch.float32))
            if self.model is not None and t >= self.until:
                z = torch.cat((q, q-prev))
                # The four-command cap requires only three pre-expiry predictions.
                span = self.interval-1 if self.burst else 8
                self.forecast = self.model(z[None], plan[None, :span])[0, :, :2]
            self.queue = plan.numpy()
            if self.start is not None:
                self.discarded += 8-age
            self.start = t
            self.calls += 1
        return self.queue[t-self.start]


def build(root, cfg, specs):
    bases, models = load_models(cfg, "cpu")
    groups = {}
    reference = None
    for name, iteration, variant, mode, fits in specs:
        for fit in fits:
            if variant == "parent":
                from .evaluate_recovery import groups as old_groups
                source = Path(settings()[0]["source"]) / "policies-cpu"
                if reference is None:
                    reference = old_groups(cfg, source)
                ctl = reference[fit]["Recovery-Continuous"]
            else:
                encoder = bases[fit]["Chunk-1"].encoder
                if variant == "expertfit":
                    policy = load_chunk(root.parent / root.name.replace("robust-cpu", "robust-expert", 1) / f"r{iteration}/aligned-{fit}.pt")
                else:
                    policy = load_chunk(root / f"r{iteration}/{variant}-{fit}.pt")
                if mode in ("dense", "burst"):
                    rule = cfg["rule"]
                    limits = np.array(rule["limits_mm"][str(fit)]["one"])*rule["threshold"]/1000
                    burst = mode == "burst"
                    ctl = Control(encoder, policy, 4 if burst else 8, models[cfg["single_index"]],
                                  limits, burst=8 if burst else 0)
                else:
                    ctl = Control(encoder, policy, int(mode))
            groups[fit, name] = ctl
    return groups


def worker(args):
    root, cfg, folder, specs, seeds = args
    runtime(True)
    controls = build(root, cfg, specs)
    with Push(cfg["simulation"]) as env:
        for seed in seeds:
            for fit, name in controls:
                for pulse in (False, True):
                    path = folder / f"{name}-{fit}-{seed}-{int(pulse)}.npz"
                    if path.exists():
                        continue
                    ctl = controls[fit, name]
                    r = execute(env, cfg, ctl, seed, pulse)
                    if isinstance(ctl, Control):
                        r.update(alarm=np.array(ctl.alarms), age=np.array(ctl.ages))
                    save(path, **r, fit=fit, method=name)


def validate(root, tag, specs, workers, split="validation"):
    spec, cfg = settings()
    if split == "validation" and tag in ("test", "final"):
        raise ValueError("Reserved test directory")
    folder = root / tag
    folder.mkdir(exist_ok=True)
    seeds = starts(spec, split)
    lock = folder / "settings.json"
    identity = dict(specs=specs, split=spec[split])
    if lock.exists() and read(lock) != identity:
        raise ValueError("Trial settings changed")
    write(lock, identity)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        list(pool.map(worker, [(root, cfg, folder, specs, seeds[i::workers]) for i in range(workers)]))
    result = {}
    for name, _, _, mode, fits in specs:
        out = {}
        for pulse in (False, True):
            hits = alarms = plans = detected = 0
            for seed in seeds:
                for fit in fits:
                    with np.load(folder / f"{name}-{fit}-{seed}-{int(pulse)}.npz") as r:
                        hits += int(r["success"])
                        plans += int(r["calls"])
                        if "alarm" in r:
                            k = int(r["k"])+1
                            detected += int(r["alarm"][k:k+4].any())
                            alarms += int(r["alarm"].sum())
            out["pulse" if pulse else "clean"] = dict(holds=hits, n=len(seeds)*len(fits),
                                                       alarms=alarms, plans=plans, detected=detected)
        result[name] = out
        print(name, out, flush=True)
    write(folder / "scores.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tag", required=True)
    parser.add_argument("models", nargs="+", help="name/round/representation/mode/seed or all")
    a = parser.parse_args()
    specs = []
    for model in a.models:
        n, i, v, m, f = model.split("/")
        specs.append([n, int(i), v, m, settings()[0]["seeds"] if f=="all" else [int(f)]])
    validate(a.root, a.tag, specs, a.workers)
