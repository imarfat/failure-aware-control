"""Reproduce the benchmark chart and position-verified, paired physical replays."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .adaptive import ERROR, SPREAD, STALL
from .adaptive_metrics import BASELINES, NAMES
from .adaptive_setup import read, write
from .adaptive_trials import filename
from .experiment import read_record
from .replay import scene
from .simulator import Fetch

TEAL, BLUE, GREY, RED = "#00796C", "#285782", "#627589", "#B6472B"
LABELS = ["Single-step BC", "Every 8", "Every 4", "Every 2", "Continuous",
          "Adaptive", "No residual", "No spread", "No stall", "Residual only"]


def chart(root, stats, timing):
    shift = stats["conditions"]["shift"]
    if not shift["Adaptive"]["episodes"]:
        raise ValueError("No valid matched shifts")
    device = stats["runtime"]["device"]
    latencies = timing["devices"][device]["conditions"]["shift"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.2), sharey=True, layout="constrained",
                             gridspec_kw={"width_ratios": [1.25, 1, 1.15]})
    continuous = latencies["Chunk-1"]["inference_ms"]
    y = np.arange(len(NAMES))
    a, b, c = axes
    for ax in axes:
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E0E7EE", linewidth=.7)
        ax.axhspan(4.53, 5.47, color="#E7F5F1", zorder=-1)
        ax.axhline(5.5, color="#BAC9D5", lw=.7)
    for i, name in enumerate(NAMES):
        group = shift[name]
        for offset, key, color in [(-.16, "recovery_pct", GREY), (.16, "success_pct", TEAL)]:
            v = group[key]
            a.barh(i + offset, v, height=.28, color=color)
            a.text(v + 1, i + offset, f"{v:.1f}", va="center", fontsize=8)
        if name not in BASELINES:
            v = group["detection_pct"]
            b.barh(i, v, height=.48, color=BLUE)
            b.text(v+2, i, f"{v:.0f}%", va="center", fontsize=9)
        else:
            b.text(3, i, "No detector", color=GREY, va="center", fontsize=9)
        t = latencies[name]["inference_ms"]
        c.barh(i, t, height=.48, color=TEAL if name == "Adaptive" else BLUE)
        c.text(t+.5, i, f"{t:.1f}", va="center", fontsize=9)
    a.set_yticks(y, LABELS)
    a.invert_yaxis()
    a.set_xlim(0, max(10, max(g["recovery_pct"] for g in shift.values()) * 1.3))
    b.set_xlim(0, 124)
    c.axvline(continuous, color=RED, linestyle="--", lw=1.3)
    c.set_xlim(0, 1.22 * max(t["inference_ms"] for t in latencies.values()))
    a.set_xlabel("Grey: any hold     Green: final hold")
    b.set_xlabel("Within four observations")
    c.set_xlabel("Dashed line: continuous replanning")
    for ax, title in zip(axes, ("Recovery and final success (%)", "Shift detection", "Inference (ms / episode)")):
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    n = shift["Adaptive"]["episodes"]
    count = latencies["Adaptive"]["episodes"]
    status = "Selected threshold" if stats["feasible"] else "Diagnostic threshold"
    fig.suptitle(f"40 mm displacement   /   {n} matched trials per controller   /   "
                 f"{count} serial {device.upper()} timing replays   /   {status}", fontsize=13, weight="bold")
    fig.savefig(root / "benchmark.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


def paired_chart(root):
    """Plot saved per-episode means without loading models or rerunning the benchmark."""
    data = read(root / "paired-latency.json")
    devices = data["devices"]
    conditions = {"clean": "Clean", "shift": "Lateral shift", "loss": "Command loss",
                  "occlusion": "Occlusion"}
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 5.3), sharey=True)
    fig.subplots_adjust(left=.128, right=.985, bottom=.15, top=.79, wspace=.12)
    top = max(s["inference_ms"] for dev in devices.values()
              for group in dev["conditions"].values() for s in group.values())
    step = max(1, int(np.ceil(top / 20) * 5))
    y = np.arange(len(NAMES))
    highlight = NAMES.index("Adaptive")
    for ax, (kind, label) in zip(axes, conditions.items()):
        x = {dev: [devices[dev]["conditions"][kind][name]["inference_ms"] for name in NAMES]
             for dev in ("cpu", "cuda")}
        ax.axhspan(highlight-.47, highlight+.47, color="#E5F4F0", zorder=-1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E5EBF0", lw=.8)
        ax.hlines(y, x["cpu"], x["cuda"], color="#B5C4CE", lw=2)
        ax.scatter(x["cpu"], y, color=BLUE, s=39, zorder=3, label="CPU")
        ax.scatter(x["cuda"], y, color=RED, marker="D", s=32, zorder=3, label="CUDA")
        for i, name in enumerate(NAMES):
            ratio = data["cuda_over_cpu"][kind][name]
            ax.text(.98, i, f"{ratio:.2f}×", transform=ax.get_yaxis_transform(),
                    fontsize=9, ha="right", va="center", color="#17334A" if i == highlight else GREY,
                    weight="bold" if i == highlight else "normal")
        ax.set_title(label, fontsize=11, weight="bold", pad=10, color="#17334A")
        ax.set_xticks(np.arange(5) * step)
        ax.set_xlim(-step*.15, step*5.25)
        ax.tick_params(length=0, pad=5, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_yticks(y, LABELS)
    axes[0].set_ylim(len(y)-.5, -.5)
    axes[0].get_yticklabels()[highlight].set_weight("bold")
    fig.text(.024, .936, "Controller inference on matched replays", fontsize=16,
             color="#17334A", weight="bold")
    fig.text(.024, .887, "Mean milliseconds per episode   /   Batch size 1   /   Ratios show CUDA time divided by CPU time",
             fontsize=10, color=GREY)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2,
               bbox_to_anchor=(.986, .974), frameon=False, handletextpad=.3)
    fig.supxlabel("Inference time per episode (ms)", fontsize=10, y=.046)
    fig.savefig(root / "paired-latency.png", dpi=170, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def examples(root, pair=("Chunk-8", "Adaptive")):
    with (root / "episodes.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["kind"] == "shift" and r["matched"] == "True"]
    baseline = {(r["fit"], r["seed"]): r for r in rows if r["method"] == pair[0]}
    chosen = {}
    for success in (True, False):
        pool = [r for r in rows if r["method"] == pair[1] and r["success"] == str(success)]
        if not pool:
            continue

        def preference(row):
            other = baseline[row["fit"], row["seed"]]
            return (int(row["pre_event"]) > 0, not row["delay_ms"],
                    other["success"] == row["success"], int(row["fit"]), int(row["seed"]))

        row = min(pool, key=preference)
        chosen["success" if success else "failure"] = dict(fit=int(row["fit"]), seed=int(row["seed"]),
                                                           k=int(row["k"]), delay_ms=int(row["delay_ms"]) if row["delay_ms"] else None)
    return chosen


def views(record, task):
    camera = mj.MjvCamera()
    camera.lookat[:] = [1.32, .75, .44]
    camera.distance, camera.azimuth, camera.elevation = .8, 235, -47
    options = mj.MjvOption()
    options.geomgroup[5] = 1
    frames = []
    with Fetch(task, render=False) as env:
        env.reset(int(record["seed"]))
        env.m.geom_rgba[env.m.geom_bodyid == env.m.body("robot0:mocap").id, 3] = 0
        env.m.tex_data[:] = np.tile([33, 48, 65], env.m.tex_data.size // 3)
        with mj.Renderer(env.m, width=416, height=296) as renderer:
            for t, block in enumerate(record["block"]):
                if t == record["k"]:
                    if not env.shift(record["delta"]):
                        raise ValueError("Invalid shift during replay")
                np.testing.assert_allclose(env.block, block, atol=1e-6, rtol=0)
                np.testing.assert_allclose(env.grip, record["grip"][t], atol=1e-6, rtol=0)
                frames.append(scene(renderer, env, camera, options))
                if t < len(record["applied"]):
                    env.step(record["applied"][t])
    return frames


def movie(root, task, meta, outcome, pair=("Chunk-8", "Adaptive"),
          labels=("Fixed interval  /  8 commands", "Adaptive replanning"), show_checks=False):
    records, images = [], []
    for name in pair:
        path = root / "test" / filename(meta["fit"], meta["seed"], "shift", name)
        records.append(read_record(path, root/"test.json"))
        images.append(views(records[-1], task))
    record = records[-1]
    k = meta["k"]
    frames = []
    fonts = {s: ImageFont.load_default(size=s) for s in (14, 16, 18, 22)}
    mint, orange, pale = "#72E3C5", "#FFB877", "#B7C9DD"
    for t in range(task["horizon"] + 1):
        img = Image.new("RGB", (880, 501), "#101E2E")
        pen = ImageDraw.Draw(img)

        def label(x, y, msg, size=16, color="#F1F6FA"):
            pen.text((x, y), msg, fill=color, font=fonts[size])

        label(16, 12, "Lateral displacement   /   40 mm", 22)
        label(603, 17, f"Reset {meta['seed']}     Step {t:02d} / 50     0.5x", 16, pale)
        for i, x in enumerate([16, 448]):
            data = records[i]
            label(x, 54, labels[i], 18, pale if not i else mint)
            if show_checks and i and t < task["horizon"]:
                renewal = data["age"][t] in (0, 8)
                checked = np.isfinite(data["error_mm"][t])
                status = "New plan" if renewal else ("Check" if checked else "Queued")
                label(x+320, 56, status, 16, mint if checked else pale)
            img.paste(images[i][t], (x, 84))
            label(x, 392, f"Goal distance    {data['distance'][t]*1000:.1f} mm", 16)
            if t == task["horizon"]:
                label(x+275, 392, "Final hold" if data["success"] else "Failed hold", 16,
                      mint if data["success"] else orange)
        label(16, 422, f"Shift at step {k}    /    Green disk marks the goal", 14, orange if t >= k else pale)
        hits = np.flatnonzero(record["alarm"][:t+1])
        if len(hits):
            j = hits[-1]
            cause = " + ".join(label for flag, label in [(ERROR, "residual"), (SPREAD, "spread"),
                                (STALL, "stall")] if record["alarm"][j] & flag)
            label(448, 422, f"Step {j}    {cause}    /    {record['dropped'][j]} discarded", 14, orange)
        else:
            label(448, 422, "No interruption", 14, pale)
        pen.line((17, 467, 863, 467), fill="#48637D", width=4)
        end = 17 + 846*t/50
        pen.line((17, 467, end, 467), fill=mint, width=4)
        sx = 17 + 846*k/50
        pen.line((sx, 452, sx, 482), fill=orange, width=3)
        for j in hits:
            x = 17 + 846*j/50
            pen.ellipse((x-5, 462, x+5, 472), fill="#FFFFFF")
        frames.append(img)
    delay = [80] * len(frames)
    delay[-1] = 1200
    frames[0].save(root / f"shift-{outcome}.gif", save_all=True, append_images=frames[1:],
                   loop=0, duration=delay, optimize=True)


def report(root):
    cfg = read(root / "manifest.json")
    chart(root, read(root / "results.json"), read(root / "latency.json"))
    chosen = examples(root)
    for outcome, meta in chosen.items():
        movie(root, cfg["simulation"]["task"], meta, outcome)
    write(root / "examples.json", chosen)
    print("Paired demonstrations", chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--paired-only", action="store_true")
    args = parser.parse_args()
    if not args.paired_only:
        report(args.run)
    if args.paired_only or (args.run / "paired-latency.json").exists():
        paired_chart(args.run)
