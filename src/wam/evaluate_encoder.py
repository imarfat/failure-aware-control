"""Score a frozen checkpoint on clean images and their paired masked frames."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .device import probe
from .vision import BlockEncoder


def summarize(errors):
    if not len(errors):
        return {"frames": 0}
    return dict(frames=len(errors), mean_mm=float(errors.mean()),
                median_mm=float(np.median(errors)), p95_mm=float(np.percentile(errors, 95)),
                rmse_mm=float(np.sqrt(np.mean(errors**2))),
                within_10mm_pct=float(100 * np.mean(errors <= 10)),
                within_30mm_pct=float(100 * np.mean(errors <= 30)))


def paired_frames(directory, excluded):
    spec = json.loads((directory / "manifest.json").read_text())
    args = spec["arguments"]
    seeds = set(range(args["start"], args["start"] + args["count"]))
    if seeds & excluded:
        raise ValueError("Held-out seeds overlap training or validation")
    n = spec["config"]["task"]["horizon"] + 1
    length = spec["config"]["disturbance"]["duration"]
    for seed in sorted(seeds):
        with np.load(directory / f"{seed:06d}-clean.npz") as a, np.load(
                directory / f"{seed:06d}-occlusion.npz") as b:
            if (not a["valid"] or not b["valid"] or a["seed"] != seed or b["seed"] != seed
                    or a["kind"] != "clean" or b["kind"] != "occlusion"):
                raise ValueError(f"Invalid pair at seed {seed}")
            for key in ("block", "contact", "k"):
                np.testing.assert_array_equal(a[key], b[key])
            masked = np.arange(int(a["k"]), int(a["k"]) + length)
            clean, occluded = a["rgb"], b["rgb"]
            changed = np.any(clean != occluded, axis=(1, 2, 3))
            np.testing.assert_array_equal(np.flatnonzero(changed), masked)
            ids = np.r_[np.arange(n), masked]
            block = a["block"][ids]
            f = 32 / np.tan(np.deg2rad(float(a["fovy"])) / 2)
            scale = f / (float(a["camera_distance"]) + a["camera_lookat"][2] - block[:, 2])
            yield dict(rgb=np.concatenate([clean, occluded[masked]]), xy=block[:, :2],
                       seed=np.full(len(ids), seed), t=ids, contact=a["contact"][ids],
                       masked=np.arange(len(ids)) >= n, matched=np.isin(ids, masked),
                       pixel=a["pixel"][ids], scale=scale)


def figures(d, errors, groups, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for name in ("clean", "contact", "paired_clean", "occlusion"):
        values = np.sort(errors[groups[name]])
        if len(values):
            axis.step(values, np.arange(1, len(values) + 1) * 100 / len(values),
                      label=name.replace("_", " "), where="post")
    axis.set(xlabel="Planar localization error (mm)", ylabel="Frames within error (%)",
             xscale="symlog", xlim=(0, max(1, float(errors.max()))), ylim=(0, 101))
    axis.grid(alpha=.2)
    axis.legend()
    fig.savefig(out / "localization.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(9, 9.6))
    predicted_pixel = d["pixel"] + (d["pred"] - d["xy"]) * d["scale"][:, None] * [1, -1]
    for row, name in enumerate(("no_contact", "contact", "occlusion")):
        ids = np.flatnonzero(groups[name])
        ordered = ids[np.argsort(errors[ids])]
        for col, quantile in enumerate((.1, .5, .95)):
            ax = axes[row, col]
            ax.axis("off")
            if not len(ids):
                continue
            i = ordered[round((len(ids) - 1) * quantile)]
            ax.imshow(d["rgb"][i], interpolation="nearest")
            ax.plot(*d["pixel"][i], "o", ms=13, mfc="none", mec="#00fff2", mew=2)
            ax.plot(*predicted_pixel[i], "x", color="#e30066", ms=11, mew=2)
            ax.set(xlim=(-.5, 63.5), ylim=(63.5, -.5))
            ax.set_title(f"{name.replace('_', ' ')}   ·   P{int(100*quantile)}   ·   {errors[i]:.1f} mm",
                         fontsize=10)
            ax.text(.025, .025, f"seed {d['seed'][i]}  /  t = {d['t'][i]}",
                    transform=ax.transAxes, fontsize=9, color="white",
                    bbox=dict(facecolor="#152335", edgecolor="none", alpha=.85))
    fig.legend(handles=[Line2D([], [], color="#009f96", marker="o", mfc="none", ls="",
                               label="Simulator centre"),
                        Line2D([], [], color="#e30066", marker="x", ls="", label="Prediction")],
               loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(out / "comparisons.png", dpi=160)
    plt.close(fig)


def report(d, out, epoch):
    errors = 1000 * np.linalg.norm(d["pred"] - d["xy"], axis=1)
    if not np.all(np.isfinite(errors)):
        raise ValueError("Non-finite localization errors")
    clean, mask, contact = ~d["masked"], d["masked"], d["contact"]
    groups = dict(clean=clean, contact=clean & contact, no_contact=clean & ~contact,
                  paired_clean=clean & d["matched"], occlusion=mask,
                  occlusion_contact=mask & contact)
    metrics = {name: summarize(errors[keep]) for name, keep in groups.items()}
    metrics["paired_mean_increase_mm"] = float((errors[mask] - errors[groups["paired_clean"]]).mean())
    metrics["checkpoint_epoch"] = epoch
    metrics["test_seeds"] = len(np.unique(d["seed"]))
    with (out / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "t", "contact", "masked", "matched", "true_x_m", "true_y_m",
                         "pred_x_m", "pred_y_m", "error_mm"])
        writer.writerows(zip(d["seed"], d["t"], contact, mask, d["matched"],
                             *d["xy"].T, *d["pred"].T, errors))
    result = json.dumps(metrics, indent=2, allow_nan=False)
    (out / "evaluation.json").write_text(result)
    figures(d, errors, groups, out)
    print(result)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    args = parser.parse_args()
    probe(require_cuda=True)
    info = json.loads((args.run / "run.json").read_text())
    batches = list(paired_frames(args.test, set(info["train_seeds"] + info["validation_seeds"])))
    data = {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}
    checkpoint = torch.load(args.run / "best.pt", map_location="cpu", weights_only=True)
    model = BlockEncoder()
    model.load_state_dict(checkpoint["model"])
    model.cuda().eval()
    images = torch.from_numpy(data["rgb"]).permute(0, 3, 1, 2)
    data["pred"] = torch.cat([model(x.cuda().float() / 255).cpu() for x in images.split(64)]).numpy()
    report(data, args.run, checkpoint["epoch"])


if __name__ == "__main__":
    main()
