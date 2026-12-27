"""Fit three dynamics models from independent whole-episode bootstrap samples."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import tomllib

import numpy as np
import torch

from .config import load
from .dynamics import ForwardModel, rollout_loss, windows
from .policy import fingerprint, frozen_encoder
from .train_policy import runtime


@torch.no_grad()
def encode(encoder, rgb, grip, device):
    images = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255
    return torch.cat((encoder(images).cpu(), torch.from_numpy(grip).float()), 1)


def dataset(folder, encoder, device, validation=False):
    episodes = []
    seeds = []
    for path in sorted(folder.rglob("*.npz")):
        with np.load(path) as a:
            if not a["valid"]:
                continue
            kind = str(a["kind"])
            if kind not in ("clean", "correction", "explore") or (validation and kind != "clean"):
                raise ValueError(f"Unexpected data source {path}")
            q = encode(encoder, a["rgb"], a["grip"], device)
            cut = int(a["k"]) if kind == "correction" else None
            episodes.append(windows(q, torch.from_numpy(a["applied"]).float(), cut))
            seeds.append(int(a["seed"]))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"Missing episodes or duplicate seeds in {folder}")
    lengths = [len(e[0]) for e in episodes]
    data = tuple(torch.cat(t).to(device) for t in zip(*episodes))
    return data, seeds, lengths


def bootstrap(lengths, seed):
    chosen = np.random.default_rng(seed).integers(len(lengths), size=len(lengths))
    edges = np.cumsum([0, *lengths])
    rows = np.concatenate([np.arange(edges[i], edges[i + 1]) for i in chosen])
    return torch.from_numpy(rows), chosen


@torch.no_grad()
def validate(model, val, scale):
    z, a, y, mask = val
    pred = model(z, a)
    error = torch.linalg.vector_norm(pred[..., :2] - y[..., :2], dim=-1)
    # A common set of complete windows for all eight horizons.
    by_age = (error[mask[:, -1]].mean(0) * 1000).tolist()
    return dict(validation_loss=rollout_loss(pred, y, mask, scale).item(),
                validation_mm=float(np.mean(by_age)), horizon_mm=by_age)


def fit(out, seed, cfg, train, val, lengths, seeds, device):
    folder = out / f"model-{seed}"
    folder.mkdir()
    torch.manual_seed(seed)
    ids, sampled = bootstrap(lengths, seed)
    ids = ids.to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    z, a, y, _ = train
    model = ForwardModel().to(device)
    model.normalize(z[ids], a[ids, 0], y[ids, 0])
    scale = z[ids, :5].std(0).clamp_min(.001)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    start = perf_counter()
    best, stale = float("inf"), 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        order = ids[torch.randperm(len(ids), device=device)]
        total = torch.zeros((), device=device)
        for batch in order.split(cfg["batch_size"]):
            state, actions, target, mask = (x.index_select(0, batch) for x in train)
            optimizer.zero_grad(set_to_none=True)
            loss = rollout_loss(model(state, actions), target, mask, scale)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        model.eval()
        row = dict(epoch=epoch, train_loss=total.item() / len(ids), **validate(model, val, scale))
        with (folder / "metrics.jsonl").open("a") as log:
            print(json.dumps(row, allow_nan=False), file=log)
        print(f"{seed} epoch {epoch}: validation {row['validation_mm']:.3f} mm", flush=True)
        if row["validation_mm"] < best:
            best, stale, selected = row["validation_mm"], 0, row
            torch.save(dict(model=model.state_dict(), seed=seed, epoch=epoch,
                            encoder_sha256=cfg["encoder_sha256"]), folder / "best.pt")
        else:
            stale += 1
            if stale >= cfg["patience"]:
                break
    report = dict(seed=seed, epochs=epoch, selected=selected, seconds=perf_counter() - start,
                  parameters=sum(p.numel() for p in model.parameters()),
                  distinct_episodes=len(set(sampled)), windows=len(ids))
    if device == "cuda":
        report.update(allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                      reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    (folder / "bootstrap.json").write_text(json.dumps([seeds[i] for i in sampled]))
    (folder / "training.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu-reference", action="store_true")
    args = parser.parse_args()
    info = runtime(args.cpu_reference)
    print(info, flush=True)
    device = info["device"]
    cfg = tomllib.loads(Path("configs/dynamics.toml").read_text())
    if args.out.exists():
        parser.error("Use a new output directory")
    for key in ("encoder", "policy"):
        cfg[key + "_sha256"] = fingerprint(cfg[key])
    if len(cfg["seeds"]) != 3 or len(set(cfg["seeds"])) != 3:
        raise ValueError("Three distinct model seeds required")
    start = perf_counter()
    encoder = frozen_encoder(cfg["encoder"], device)
    source = Path(cfg["dataset"])
    train, seeds, lengths = dataset(source / "train", encoder, device)
    val, validation, _ = dataset(source / "validation", encoder, device, True)
    e = cfg["evaluation"]
    test = set(range(e["start"], e["start"] + e["count"]))
    if set(seeds) & set(validation) or test & set(seeds + validation):
        raise ValueError("Overlapping train/validation/evaluation seeds")
    cfg.update(simulation=load(), runtime=info, cache_seconds=perf_counter() - start, train_windows=len(train[0]),
               train_seeds=seeds, validation_seeds=validation)
    args.out.mkdir(parents=True)
    (args.out / "run.json").write_text(json.dumps(cfg, indent=2))
    print("Training windows:", len(train[0]), flush=True)
    reports = [fit(args.out, s, cfg, train, val, lengths, seeds, device) for s in cfg["seeds"]]
    (args.out / "training.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
