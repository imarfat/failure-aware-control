"""Rebuild figures and example replays from a completed benchmark."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .replay import replay


def learning(root, cfg):
    fig, grid = plt.subplots(2, 2, figsize=(10, 6), constrained_layout=True, sharex=True)
    for i, label in enumerate(["Single-step BC", "Eight-step chunk"]):
        h = (1, 8)[i]
        traces = []
        for seed in cfg["profile"]["seeds"]:
            directory = root / f"s{seed}-h{h}"
            epochs = [json.loads(line) for line in (directory / "epochs.jsonl").read_text().splitlines()]
            traces.append(epochs)
            selected = json.loads((directory / "training.json").read_text())["best"]
            grid[1, i].scatter(selected["epoch"], selected["clean_success"] * 100,
                               facecolors="none", edgecolors="#8c211f", s=70, zorder=5)
        for j, key, colour, text in [(0, "train_l1", "#335a79", "Training"),
                                     (0, "val_l1", "#bc4628", "Validation"),
                                     (1, "clean_success", "#007c76", "Clean success")]:
            for n, trace in enumerate(traces):
                grid[j, i].plot([r["epoch"] for r in trace], [r[key] * (100 if j else 1) for r in trace],
                                color=colour, label=text if n == 0 else None, lw=1.6)
            grid[j, i].grid(alpha=.16)
        grid[0, i].set_title(label, fontweight="bold")
        grid[0, i].legend(frameon=False)
        grid[1, i].set(ylim=(-5, 105), xlabel="Epoch")
    grid[0, 0].set_ylabel("Mean absolute action error")
    grid[1, 0].set_ylabel("Clean validation success (%)")
    fig.suptitle("Training on " + cfg["runtime"]["device"].upper() +
                 "   /   Circles mark the selected checkpoints", fontsize=12)
    fig.savefig(root / "curves.png", dpi=160)
    plt.close(fig)


def benchmark(root, results):
    table = results["conditions"]
    names = list(table["clean"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    x = np.arange(len(table))
    for j, name in enumerate(names):
        colour = ["#335a79", "#00877b", "#bb522e", "#81519a", "#ba810f"][j]
        width = .84 / len(names)
        for ax, metric in zip(axes, ["success_pct", "inference_ms"]):
            ax.bar(x + width * (j - (len(names) - 1) / 2),
                   [r[name].get(metric, np.nan) for r in table.values()], width,
                   label=name, color=colour)
            ax.set_xticks(x, ["Clean", "Shift", "Command loss", "Occlusion"])
    axes[0].set(title="Final hold success (%)", ylim=(0, 105))
    axes[1].set_title("Mean inference time per episode (ms)")
    axes[1].axhline(results["validation_budget_ms"], color="#565656", ls="--", label="Validation budget")
    axes[1].legend(loc="upper center", bbox_to_anchor=(-.04, -.12), ncol=len(names)+1, frameon=False)
    fig.savefig(root / "benchmark.png", dpi=160)
    plt.close(fig)


def diagnostics(root, cfg):
    """Report exposure to masking, time to recover, and pooled per-tick timings."""
    folder = root / "evaluation"
    with (folder / "episodes.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["matched"] == "True"]
    task = cfg["simulation"]["task"]
    duration = cfg["simulation"]["disturbance"]["duration"]
    stats = {}
    for method in dict.fromkeys(r["method"] for r in rows):
        recoveries, ticks = [], []
        shifts = masks = seen = 0
        stride = 1 if method == "BC" else int(method.split("-")[1])
        for r in rows:
            if r["method"] != method:
                continue
            with np.load(folder / r["file"]) as rec:
                ticks.append(rec["timing"])
                k = int(rec["k"])
                if r["kind"] == "occlusion":
                    masks += 1
                    seen += any(t % stride in (0, stride - 1) for t in range(k, k + duration))
                if r["kind"] == "shift":
                    shifts += 1
                    hits = rec["distance"][k:] <= task["tolerance"]
                    for j in range(len(hits) - task["hold"] + 1):
                        if hits[j:j + task["hold"]].all():
                            recoveries.append(j * 40)
                            break
        t = np.concatenate(ticks)
        stats[method] = dict(shift_trials=shifts, no_recovery=shifts - len(recoveries),
                             median_recovery_ms=np.median(recoveries) if recoveries else None,
                             masked_trials=masks, encoded_mask_trials=seen,
                             mean_inference_ms=t[:, 0].mean(), p95_inference_ms=np.percentile(t[:, 0], 95),
                             p95_loop_ms=np.percentile(t[:, 3], 95), loop_misses=int((t[:, 3] > 40).sum()))
    (root / "diagnostics.json").write_text(json.dumps(stats, indent=2))


def examples(root):
    folder = root / "evaluation"
    with (folder / "episodes.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["matched"] == "True"]
    chosen = {}
    for method in ("BC", "Chunk-8"):
        for outcome in ("success", "failure"):
            cases = [r for r in rows if r["method"] == method and
                     (r["success"] == "True") == (outcome == "success")]
            if not cases:
                continue
            # Deterministic selection prioritizes clean successes and shifted failures.
            preferred = "clean" if outcome == "success" else "shift"
            case = next((r for r in cases if r["kind"] == preferred), cases[0])
            filename = f"{method}-{outcome}.gif"
            replay(folder / case["file"], root / filename)
            chosen[filename] = case
    (root / "examples.json").write_text(json.dumps(chosen, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    root = parser.parse_args().run
    cfg = json.loads((root / "run.json").read_text())
    learning(root, cfg)
    results = json.loads((root / "evaluation/results.json").read_text())
    benchmark(root, results)
    diagnostics(root, cfg)
    examples(root)
    print("Reports saved in", root)


if __name__ == "__main__":
    main()
