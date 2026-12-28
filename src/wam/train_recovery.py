"""Fine-tune independent copies of the eight-step MLP on a mixture of expert data."""
import argparse
from copy import deepcopy
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .adaptive_setup import load_models, read, starts, write
from .policy import demonstrations, features, fingerprint, imitation, targets
from .experiment import freeze_inputs, read_record
from .recovery_data import handoff, source_config
from .train_policy import runtime


@torch.no_grad()
def corrections(root, cfg, split, encoder, device):
    batches = []
    for seed in starts(cfg["experiment"], split):
        with np.load(root / split / f"{seed}.npz", allow_pickle=False) as rec:
            if int(rec["seed"]) != seed:
                raise ValueError("Incorrect corrective episode identifier")
            if not rec["success"]:
                continue
            at = int(rec["at"])
            if rec["source_success"] or at != handoff(rec):
                raise ValueError("Expert suffix does not start at a failed policy renewal")
            actions = torch.from_numpy(rec["intended"]).float()
            if len(actions) + at != cfg["simulation"]["task"]["horizon"]:
                raise ValueError("Incomplete expert suffix")
            rgb = torch.from_numpy(rec["rgb"][:-1]).permute(0, 3, 1, 2)
            xy = encoder(rgb.to(device).float() / 255).cpu()
            q = torch.cat((xy, torch.from_numpy(rec["grip"][:-1]).float()), 1)
            goal = torch.from_numpy(rec["goal"]).float().expand(len(actions), 2)
            x = features(q[1:], q[:-1], goal)
            batches.append((x, *targets(actions)))
    if not batches:
        raise ValueError("No successful expert suffixes")
    return tuple(torch.cat(t).to(device) for t in zip(*batches))


def validate(model, original, recovery, weight):
    with torch.inference_mode():
        old = float(imitation(model(original[0]), *original[1:]))
        new = float(imitation(model(recovery[0]), *recovery[1:]))
    return dict(original_l1=old, correction_l1=new, mixed_l1=(1-weight)*old + weight*new)


def fit(folder, seed, model, cfg, train, val, parent, continued=False):
    folder.mkdir()
    torch.manual_seed(seed)
    opts = cfg["experiment"]["fit"]
    device = model.mean.device
    weight = opts["correction_fraction"]
    batch = opts["batch_size"]
    n_new = round(weight * batch)
    n_old = batch - n_new
    if not 0 < n_new < batch:
        raise ValueError("Each batch must contain both data sources")
    model.requires_grad_(True)
    optim = torch.optim.AdamW(model.parameters(), lr=opts["learning_rate"], weight_decay=1e-4)
    old, new = train
    # Match the number of examples and optimizer steps in the continuation control.
    if continued:
        new = old
    steps = ceil(len(old[0]) / n_old)
    start = perf_counter()
    history = [dict(epoch=0, **validate(model, *val, weight))]
    best = None
    for epoch in range(1, opts["epochs"]+1):
        model.train()
        order = torch.randperm(len(old[0]), device=device)
        # Pad the shuffled original set at the end of the last batch.
        order = torch.cat((order, order[:steps*n_old-len(order)]))
        losses = []
        for ids in order.split(n_old):
            extra = torch.randint(len(new[0]), (n_new,), device=device)
            x, y, mask = (torch.cat((a[ids], b[extra])) for a, b in zip(old, new))
            loss = imitation(model(x), y, mask)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses.append(loss.detach())
        model.eval()
        entry = dict(epoch=epoch, train_l1=float(torch.stack(losses).mean()),
                     **validate(model, *val, weight))
        history.append(entry)
        if best is None or entry["mixed_l1"] < best["mixed_l1"]:
            best = entry
            torch.save(dict(model=model.state_dict(), seed=seed, horizon=8,
                            encoder_sha256=cfg["hashes"]["runs/encoder-42/best.pt"],
                            parent_sha256=fingerprint(parent), **entry), folder / "best.pt")
    result = dict(seed=seed, parameters=sum(p.numel() for p in model.parameters()),
                  seconds=perf_counter()-start, original_per_batch=batch if continued else n_old, recovery_per_batch=0 if continued else n_new,
                  best=best, history=history, sha256=fingerprint(folder / "best.pt"))
    write(folder / "training.json", result)
    print("Policy", seed, "selected", best, flush=True)
    return result


def train(root, device, continued=False):
    cfg = read(root / "manifest.json")
    if cfg != source_config(root):
        raise ValueError("Collection settings changed")
    lock = root/"collection-lock.json"
    freeze_inputs(lock, dict(manifest=fingerprint(root/"manifest.json")), create=False)
    for split in ("train", "holdout"):
        for seed in starts(cfg["experiment"], split):
            read_record(root/split/f"{seed}.npz", lock)
    summary = read(root / "collection.json")
    info = runtime(device == "cpu")
    bases, _ = load_models(cfg, device)
    encoder = next(iter(bases.values()))["Chunk-8"].encoder
    pc = read(Path(cfg["policies"]) / "run.json")
    out = root / f"policies-{device}"
    if continued:
        out = out / "continued"
    out.mkdir()
    start = perf_counter()
    data = {}
    for split, folder, key in (("train", "train", "train_seeds"), ("holdout", "validation", "val_seeds")):
        old, seeds = demonstrations(Path("data/encoder-v1") / folder, encoder, device)
        if sorted(seeds) != pc[key] or max(seeds) >= 14000:
            raise ValueError("Original demonstration partition changed")
        new = corrections(root, cfg, split, encoder, device)
        if len(new[0]) != summary[split]["labels"]:
            raise ValueError("Incorrect correction count")
        data[split] = old, new
        print(split, "original and corrective labels", len(old[0]), len(new[0]), flush=True)
    report = dict(runtime=info, cache_seconds=perf_counter()-start, fits={},
                  manifest_sha256=fingerprint(root / "manifest.json"))
    for seed, base in bases.items():
        parent = Path(cfg["policies"]) / f"s{seed}-h8/best.pt"
        model = deepcopy(base["Chunk-8"].policy)
        report["fits"][str(seed)] = fit(out / f"s{seed}-h8", seed, model, cfg,
                                        data["train"], data["holdout"], parent, continued)
    write(out / "training.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--continued", action="store_true")
    args = parser.parse_args()
    train(args.run, args.device, args.continued)
