"""Fit masked action chunks on cumulative expert queries and clean rehearsal."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .adaptive_setup import load_models, read, write
from .aggregate import collection_inputs
from .experiment import freeze_inputs, read_record
from .policy import fingerprint, targets
from .robust_diagnosis import settings
from .robust_policy import Chunk, encode, load_chunk, project
from .train_policy import runtime


@torch.no_grad()
def cache_clean(root, cfg):
    path = root / "clean.pt"
    files = sorted(Path("data/encoder-v1/train/clean").glob("*.npz"))
    if [p.name for p in files] != [f"{s:06d}-clean.npz" for s in range(1000, 1400)]:
        raise ValueError("Missing or unexpected rehearsal demonstrations")
    encoder_path = read(Path(cfg["policies"])/"run.json")["encoder"]
    if fingerprint(encoder_path) != cfg["hashes"][encoder_path]:
        raise ValueError("Changed rehearsal encoder")
    inputs = dict(encoder=cfg["hashes"][encoder_path], files={p.name: fingerprint(p) for p in files})
    lock = root/"clean-lock.json"
    if path.exists():
        freeze_inputs(lock, dict(inputs, cache=fingerprint(path)), create=False)
        return torch.load(path, weights_only=True)
    if lock.exists():
        raise ValueError("Missing locked rehearsal cache")
    bases, _ = load_models(cfg, "cpu")
    encoder = bases[42]["Chunk-1"].encoder
    records = []
    for file in files:
        with np.load(file) as r:
            if not r["valid"] or not r["success"]:
                continue
            if int(r["seed"]) != int(file.name[:6]) or str(r["kind"]) != "clean":
                raise ValueError("Unexpected rehearsal split")
            image = torch.from_numpy(r["rgb"][:-1]).permute(0, 3, 1, 2).float()/255
            q = torch.cat((encoder(image), torch.from_numpy(r["grip"][:-1]).float()), 1)
            records.append((q, torch.tensor(r["goal"]).float(), torch.tensor(r["intended"]).float(), 0))
    if not records:
        raise ValueError("Missing clean training demonstrations")
    torch.save(records, path)
    freeze_inputs(lock, dict(inputs, cache=fingerprint(path)))
    return records


def examples(q, goal, labels, switch, variant):
    ids = torch.arange(len(q))
    x, basis = encode(q, q[(ids-1).clamp_min(0)], q[(ids-4).clamp_min(0)],
                      goal.expand(len(q), 2), variant)
    y, mask = targets(labels)
    # Before takeover only the current expert query labels the learner state.
    # Later queries on a learner trajectory are not a teacher action sequence.
    mask[:switch, 1:] = False
    return x, project(y, basis).clamp(-1, 1), mask


def aggregate(root, iteration, spec, cfg):
    mode = None
    samples = []
    for i in range(1, iteration+1):
        folder = root / f"r{i}"
        lock = folder/"collection.json"
        saved = read(lock)
        flags = (saved.get("synchronize", False), saved.get("expert_only", False))
        if mode is not None and flags != mode:
            raise ValueError("Mixed collection protocols")
        mode = flags
        freeze_inputs(lock, collection_inputs(root, i, spec, cfg, *flags), create=False)
        start = spec["train_start"] + (i-1)*spec["episodes_per_round"]
        for seed in range(start, start + spec["episodes_per_round"]):
            r = read_record(folder / f"samples/{seed}.npz", lock)
            if (int(r["seed"]) != seed or (r["pulse"] and r["switch"] <= r["k"])
                    or r["fit"] != spec["seeds"][(seed-start) % len(spec["seeds"])]
                    or r["pulse"] != bool((seed-start) % 2)):
                raise ValueError("Invalid training trace")
            samples.append((torch.tensor(r["q"]), torch.tensor(r["goal"]).float(),
                            torch.tensor(r["teacher"]).float(), int(r["switch"])))
    return samples


def fit(root, iteration, variant, seed, data):
    torch.manual_seed(seed)
    x, y, mask = data
    path = root / f"r{iteration}/{variant}-{seed}.pt"
    if path.exists():
        raise FileExistsError(path)
    if iteration == 1:
        model = Chunk(variant)
        model.center.copy_(x.mean(0))
        model.scale.copy_(x.std(0).clamp_min(.001))
    else:
        model = load_chunk(root / f"r{iteration-1}/{variant}-{seed}.pt").train().requires_grad_(True)
    optim = torch.optim.AdamW(model.parameters(), lr=.001 if iteration == 1 else .00045,
                              weight_decay=1e-4)
    start = perf_counter()
    history = []
    for _ in range(30 if iteration == 1 else 12):
        losses = []
        for ids in torch.randperm(len(x)).split(256):
            diff = (model(x[ids])-y[ids]).abs().mean(-1)
            valid = mask[ids]
            loss = .5*(diff[:, 0] + (diff*valid).sum(1)/valid.sum(1)).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses.append(loss.detach())
        history.append(float(torch.stack(losses).mean()))
    seconds = perf_counter()-start
    torch.save(dict(model=model.state_dict(), variant=variant, seed=seed, iteration=iteration), path)
    info = dict(variant=variant, seed=seed, iteration=iteration, seconds=seconds, loss=history,
                samples=len(x), parameters=sum(p.numel() for p in model.parameters()),
                sha256=fingerprint(path))
    write(path.with_suffix(".json"), info)
    print(path, seconds, history[-1], flush=True)


def train(root, iteration, variant, seeds):
    runtime(True)
    spec, cfg = settings()
    data = cache_clean(root, cfg) + aggregate(root, iteration, spec, cfg)
    batches = [examples(*r, variant) for r in data]
    tensors = tuple(torch.cat(t) for t in zip(*batches))
    for seed in seeds:
        fit(root, iteration, variant, seed, tensors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--variant", choices=["world", "aligned", "history"], required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()
    train(args.root, args.round, args.variant, args.seeds)
