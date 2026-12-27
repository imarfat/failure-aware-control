"""Reproduce the CPU deployment timing, validation curves and paired physical replays."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .adaptive_latency import replay
from .adaptive_setup import read, starts, write
from .adaptive_trials import filename
from .evaluate_recovery import NAMES, groups
from .policy import fingerprint
from .pulse import step
from .replay import scene
from .simulator import Fetch


def timing(folder, cfg):
    controllers = groups(cfg, folder)
    cases = list(starts(cfg["experiment"], "test"))[:12]
    ticks = {name: [] for name in NAMES}
    for fit, group in controllers.items():
        for seed in cases:
            offset = (seed + fit) % len(NAMES)
            for name in NAMES[offset:] + NAMES[:offset]:
                with np.load(folder / "test" / filename(fit, seed, "pulse", name)) as d:
                    data = {k: d[k] for k in ("rgb", "grip", "goal")}
                    if seed == cases[0]:
                        replay(group[name], data)
                    elapsed, calls = replay(group[name], data)
                    if calls != int(d["calls"]):
                        raise ValueError("Replay diverged from rollout")
                    ticks[name].append(elapsed)
    np.savez_compressed(folder / "latency.npz", **ticks)
    result = {}
    for name, samples in ticks.items():
        a = np.array(samples)
        result[name] = dict(n=len(samples), ms=float(a.sum(1).mean()),
                            p95_ms=float(np.percentile(a, 95)), misses=int((a > 40).sum()))
    write(folder / "latency.json", dict(device="cpu", threads=1, resets=cases, pulse=result))


def chart(folder):
    fits = [read(folder / f)["fits"] for f in ("continued/training.json", "training.json")]
    data = read(folder / "test.json")["conditions"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    for ax, (key, title) in zip(axes, (("original_l1", "Original demonstrations"),
                                      ("correction_l1", "Failure corrections"))):
        for run, label, colour in zip(fits, ("Original data only", "Recovery mixture"),
                                      ("#456481", "#00776B")):
            curves = np.array([[entry[key] for entry in v["history"]] for v in run.values()])
            epochs = np.arange(curves.shape[1])
            ax.fill_between(epochs, curves.min(0), curves.max(0), color=colour, alpha=.10)
            ax.plot(epochs, curves.mean(0), color=colour, marker=".", label=label, lw=2)
        ax.set_title(title, fontsize=11, weight="bold")
        ax.set_xlabel("Fine-tuning epoch")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Held-out absolute action error")
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("Validation error across three policies", weight="bold")
    fig.savefig(folder / "curves.png", dpi=160)
    plt.close(fig)
    order = ("Base-Dense", "Continued-Dense", "Recovery-Dense", "Base-Every-4",
             "Recovery-Every-4", "Base-Continuous", "Recovery-Continuous")
    labels = ["Dense  /  Parent", "Dense  /  Continued", "Dense  /  Recovery",
              "Every 4  /  Parent", "Every 4  /  Recovery", "Continuous  /  Parent",
              "Continuous  /  Recovery"]
    colors = ["#00776B" if n.startswith("Recovery") else "#526A83" for n in order]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, layout="constrained")
    for ax, kind, title in zip(axes, ("clean", "pulse"), ("Clean", "Lateral force pulse")):
        v = [100 * data[kind][n]["holds"] / data[kind][n]["n"] for n in order]
        bars = ax.barh(np.arange(len(order)), v, color=colors, height=.54)
        ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
        ax.set_xlim(0, 100)
        ax.set_yticks(np.arange(len(order)), labels)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.2)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
        for y in [2.5, 4.5]:
            ax.axhline(y, color="#CAD4DB", lw=.8)
        ax.set_title(title, weight="bold", fontsize=11)
    axes[0].invert_yaxis()
    fig.suptitle("Final hold success with frozen and fine-tuned policies", weight="bold")
    fig.savefig(folder / "benchmark.png", dpi=160)
    plt.close(fig)


def render(record, task):
    camera, options = mj.MjvCamera(), mj.MjvOption()
    camera.lookat[:] = [1.32, .75, .44]
    camera.distance, camera.azimuth, camera.elevation = .8, 235, -47
    options.geomgroup[5] = 1
    frames = []
    with Fetch(task, render=False) as env:
        env.reset(int(record["seed"]))
        env.m.geom_rgba[env.m.geom_bodyid == env.m.body("robot0:mocap").id, 3] = 0
        env.m.tex_data[:] = np.tile([33, 48, 65], env.m.tex_data.size // 3)
        with mj.Renderer(env.m, width=416, height=296) as renderer:
            for t, block in enumerate(record["block"]):
                np.testing.assert_allclose(env.block, block, atol=1e-6, rtol=0)
                np.testing.assert_allclose(env.grip, record["grip"][t], atol=1e-6, rtol=0)
                frames.append(scene(renderer, env, camera, options))
                if t == record["k"]:
                    step(env, record["applied"][t], record["force"])
                elif t < task["horizon"]:
                    env.step(record["applied"][t])
    return frames


def examples(folder, cfg):
    with (folder / "test.csv").open() as stream:
        rows = {(int(r["seed"]), int(r["fit"]), r["method"]): r["success"] == "True"
                for r in csv.DictReader(stream) if r["kind"] == "pulse"}
    chosen = {}
    for event, win in (("gain", True), ("loss", False)):
        candidates = [(seed, fit) for seed, fit, name in rows if name == "Recovery-Dense"
                      and rows[seed, fit, name] == win and rows[seed, fit, "Base-Dense"] != win]
        if not candidates:
            continue
        seed, fit = min(candidates)
        records, views = [], []
        for method in ("Base-Dense", "Recovery-Dense"):
            with np.load(folder / "test" / filename(fit, seed, "pulse", method)) as d:
                records.append(dict(d))
            views.append(render(records[-1], cfg["simulation"]["task"]))
        k = int(records[0]["k"])
        chosen[event] = dict(seed=seed, fit=fit, k=k, force=records[0]["force"].tolist(),
                             final_mm=[float(d["final_mm"]) for d in records])
        frames = []
        font = ImageFont.load_default(size=17)
        for t in range(len(views[0])):
            img = Image.new("RGB", (880, 456), "#101E2E")
            pen = ImageDraw.Draw(img)
            accent = "#FFBC77" if k <= t <= k+1 else "#D5E4F0"
            pen.text((16, 12), f"Lateral force pulse   /   {cfg['experiment']['force_n']:g} N for 40 ms at step {k}",
                     font=font, fill=accent)
            pen.text((606, 12), f"Reset {seed}     Step {t:02d}     0.5x", font=font, fill="white")
            for idx, (name, x) in enumerate((("Parent policy", 16), ("Recovery-aware policy", 448))):
                d = records[idx]
                pen.text((x, 48), name, fill="#7BE7C6" if idx else "#DFE9F3", font=font)
                img.paste(views[idx][t], (x, 77))
                pen.text((x, 386), f"Goal distance   {1000*d['distance'][t]:.1f} mm", font=font, fill="white")
                hits = np.flatnonzero(d["alarm"][:t+1])
                note = f"Last interruption at step {hits[-1]}" if len(hits) else "No interruption"
                if t == len(views[0])-1:
                    note = "Final hold" if d["success"] else "Failed hold"
                pen.text((x, 418), note, fill="#AEC9DC", font=font)
            frames.append(img)
        frames[0].save(folder / f"pulse-{event}.gif", save_all=True, append_images=frames[1:],
                       duration=[80]*(len(frames)-1)+[1200],
                       loop=0)
    write(folder / "examples.json", chosen)


def report(root, device):
    folder = root / f"policies-{device}"
    cfg = read(root / "manifest.json")
    lock = read(folder / "test-lock.json")
    for key, path in (("manifest", root / "manifest.json"), ("training", folder / "training.json"),
                      ("continued", folder / "continued/training.json"), ("pilot", folder / "pilot.json")):
        if fingerprint(path) != lock[key]:
            raise ValueError("Benchmark inputs changed")
    timing(folder, cfg)
    chart(folder)
    examples(folder, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    args = parser.parse_args()
    report(args.run, args.device)
