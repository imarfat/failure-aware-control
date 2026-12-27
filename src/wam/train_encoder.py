"""Fit the supervised visual baseline. This stage requires CUDA."""
import argparse
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import load
from .device import probe
from .vision import BlockEncoder, splits


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    errors = []
    for images, labels in loader:
        predicted = model(images.to(device))
        errors.append(torch.linalg.vector_norm(predicted - labels.to(device), dim=1))
    mm = 1000 * torch.cat(errors).cpu()
    p50, p95 = mm.quantile(torch.tensor([.50, .95])).tolist()
    return dict(median_mm=p50, p95_mm=p95, val_rmse_mm=mm.square().mean().sqrt().item())


def curves(history, path):
    import matplotlib.pyplot as plt
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, title, first, second, labels in [
        (axes[0], "Planar RMSE", "train_rmse_mm", "val_rmse_mm", ("Training", "Validation")),
        (axes[1], "Validation distance", "median_mm", "p95_mm", ("Median", "95th percentile")),
    ]:
        for key, label, colour in zip((first, second), labels, ("#335A79", "#8C211F")):
            ax.plot(epochs, [r[key] for r in history], ".-", color=colour, label=label)
        ax.set(title=title, xlabel="Epoch", ylabel="Error (mm)")
        ax.grid(alpha=.2)
        ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fetch.toml")
    for option in ("train", "validation", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--require-cuda", action="store_true", help="CUDA is always required")
    args = parser.parse_args()
    cfg = load(args.config)["training"]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    info = probe(require_cuda=True)
    device = info["device"]
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if args.out.exists():
        parser.error(f"{args.out} already exists. Move it aside before starting another run.")
    train, val = splits(args.train, args.validation)
    batches = DataLoader(train, batch_size=cfg["batch_size"], shuffle=True,
                         generator=torch.Generator().manual_seed(seed))
    validation = DataLoader(val, batch_size=cfg["batch_size"])
    torch.cuda.reset_peak_memory_stats()
    model = BlockEncoder().to(device)
    params = sum(p.numel() for p in model.parameters())
    if params != 145602:
        raise RuntimeError(f"Unexpected parameter count {params}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = dict(training=cfg, runtime=info, train_seeds=sorted(train.seeds),
                    validation_seeds=sorted(val.seeds), inputs=vars(args), parameters=params,
                    train_frames=len(train), validation_frames=len(val))
    (args.out / "run.json").write_text(json.dumps(metadata, default=str, indent=2))
    print(info, f"Training frames {len(train)}, validation frames {len(val)}")
    best, stale, history = float("inf"), 0, []
    torch.cuda.synchronize()
    start = perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        tick = perf_counter()
        model.train()
        squared = torch.zeros((), device=device)
        for images, labels in batches:
            optimizer.zero_grad(set_to_none=True)
            error = model(images.to(device)) - labels.to(device)
            loss = error.square().sum(dim=1).mean()
            loss.backward()
            optimizer.step()
            squared += loss.detach() * len(images)
        mse = squared.item() / len(train)
        metrics = dict(epoch=epoch, train_mse_m2=mse, train_rmse_mm=1000 * math.sqrt(mse),
                       **evaluate(model, validation, device))
        torch.cuda.synchronize()
        metrics.update(seconds=perf_counter() - tick,
                       peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                       peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
        line = json.dumps(metrics, allow_nan=False)
        with (args.out / "metrics.jsonl").open("a") as stream:
            print(line, file=stream)
        print(line, flush=True)
        history.append(metrics)
        improved = metrics["median_mm"] < best
        if improved:
            best, stale, best_epoch = metrics["median_mm"], 0, epoch
        else:
            stale += 1
        for name in (["best.pt", "last.pt"] if improved else ["last.pt"]):
            temp = args.out / (name + ".tmp")
            torch.save(dict(model=model.state_dict(), **metrics), temp)
            temp.replace(args.out / name)
        if stale >= cfg["patience"]:
            break
    torch.cuda.synchronize()
    report = dict(epochs=epoch, best_epoch=best_epoch, best_median_mm=best,
                  training_seconds=perf_counter() - start,
                  peak_allocated_mib=metrics["peak_allocated_mib"],
                  peak_reserved_mib=metrics["peak_reserved_mib"])
    (args.out / "training.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    curves(history, args.out / "curves.png")


if __name__ == "__main__":
    main()
