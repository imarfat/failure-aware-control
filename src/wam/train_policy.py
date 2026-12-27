"""Fit independent cloned policies, selecting by closed-loop clean success."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
import tomllib

import torch

from .config import load
from .device import probe
from .policy import Controller, Policy, demonstrations, fingerprint, frozen_encoder, imitation
from .policy_rollout import rollout
from .simulator import Fetch


def runtime(cpu):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if cpu:
        return dict(device="cpu", torch=str(torch.__version__), threads=1)
    return dict(**probe(require_cuda=True), threads=1)


def fit(folder, seed, horizon, cfg, train, val, encoder, env, device):
    folder.mkdir()
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = Policy(horizon).to(device)
    model.mean.copy_(train[0].mean(0))
    model.std.copy_(train[0].std(0).clamp_min(.001))
    opts = cfg["fit"]
    opt = torch.optim.AdamW(model.parameters(), lr=opts["learning_rate"],
                            weight_decay=opts["weight_decay"])
    start = opts["validation_start"]
    starts = range(start, start + cfg["profile"]["validation_count"])
    control = Controller(encoder, model, horizon)
    best, stale, elapsed = None, 0, 0.
    begin = perf_counter()
    for epoch in range(1, opts["epochs"] + 1):
        tick = perf_counter()
        model.train()
        total = torch.zeros((), device=device)
        order = torch.randperm(len(train[0]), device=device)
        for ids in order.split(opts["batch_size"]):
            x, y, mask = (tensor.index_select(0, ids) for tensor in train)
            opt.zero_grad(set_to_none=True)
            loss = imitation(model(x), y, mask)
            loss.backward()
            opt.step()
            total += loss.detach() * len(ids)
        train_loss = total.item() / len(order)
        elapsed += perf_counter() - tick
        model.eval()
        with torch.no_grad():
            validation = imitation(model(val[0]), *val[1:]).item()
        won = sum(rollout(env, cfg["simulation"], control, s, "clean")["success"] for s in starts)
        metrics = dict(epoch=epoch, train_l1=train_loss, val_l1=validation,
                       clean_success=won / len(starts), seconds=perf_counter() - tick)
        with (folder / "epochs.jsonl").open("a") as stream:
            print(json.dumps(metrics, allow_nan=False), file=stream)
        print(f"{seed} H={horizon} epoch {epoch}: {train_loss:.4f}/{validation:.4f}, "
              f"clean {won}/{len(starts)}", flush=True)
        rank = (won, -validation)
        if best is None or rank > best:
            best, stale, selected = rank, 0, metrics
            torch.save(dict(model=model.state_dict(), horizon=horizon, seed=seed,
                            encoder_sha256=cfg["encoder_sha256"], **metrics), folder / "best.pt")
        else:
            stale += 1
            if stale >= opts["patience"]:
                break
    report = dict(epochs=epoch, best=selected, seconds=perf_counter() - begin,
                  optimization_seconds=elapsed, parameters=sum(p.numel() for p in model.parameters()))
    if device == "cuda":
        report.update(allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                      reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    (folder / "training.json").write_text(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu-reference", action="store_true")
    parser.add_argument("--encoder", type=Path, default=Path("runs/encoder-42/best.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/encoder-v1"))
    args = parser.parse_args()
    info = runtime(args.cpu_reference)
    print(info, flush=True)
    device = info["device"]
    settings = tomllib.loads(Path("configs/policy.toml").read_text())
    profile = settings["reference" if args.cpu_reference else "benchmark"]
    config = dict(simulation=load(), fit=settings["fit"], profile=profile, runtime=info,
                  encoder=str(args.encoder), encoder_sha256=fingerprint(args.encoder))
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    encoder = frozen_encoder(args.encoder, device)
    tic = perf_counter()
    train, train_seeds = demonstrations(args.data / "train", encoder, device)
    val, val_seeds = demonstrations(args.data / "validation", encoder, device)
    start = settings["fit"]["validation_start"]
    validation = set(range(start, start + profile["validation_count"]))
    if (train_seeds & val_seeds or not validation <= val_seeds or
            (train_seeds | val_seeds) & set(range(5000, 5000 + profile["test_count"]))):
        raise ValueError("Check seed partitions")
    config.update(cache_seconds=perf_counter() - tic, train_samples=len(train[0]),
                  train_seeds=sorted(train_seeds), val_seeds=sorted(val_seeds))
    print("Cached examples:", config["train_samples"], flush=True)
    args.out.mkdir(parents=True)
    (args.out / "run.json").write_text(json.dumps(config, indent=2))
    with Fetch(config["simulation"]["task"]) as env:
        for seed in profile["seeds"]:
            for horizon in (1, 8):
                fit(args.out / f"s{seed}-h{horizon}", seed, horizon, config,
                    train, val, encoder, env, device)
    if fingerprint(args.encoder) != config["encoder_sha256"]:
        raise RuntimeError("Encoder changed during training")


if __name__ == "__main__":
    main()
