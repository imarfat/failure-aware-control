"""Rebuild the dynamics figures from recorded forecasts, without simulation."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .dynamics import H
from .evaluate_dynamics import measurements, masks

BLUE, RED, TEAL, INK, GREY = "#285D89", "#B44232", "#007669", "#182D3C", "#647585"
STEPS = np.arange(1, H + 1)


def save(fig, root, name, metadata=None):
    fig.savefig(root / name, dpi=160, bbox_inches="tight", pad_inches=.18, metadata=metadata)
    plt.close(fig)


def performance(root, cfg, groups):
    fig, grid = plt.subplots(2, 2, figsize=(11, 7.3), constrained_layout=True)
    for seed, colour in zip(cfg["seeds"], [TEAL, BLUE, RED]):
        path = root / f"model-{seed}/metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        grid[0, 0].plot([r["epoch"] for r in rows], [r["validation_mm"] for r in rows],
                        lw=2, color=colour, label=f"Seed {seed}")
    grid[0, 0].set(title="Validation against camera estimates", xlabel="Epoch")
    for ax, group, title in [(grid[0, 1], "clean", "All clean plans"),
                             (grid[1, 0], "contact", "Clean plans with contact")]:
        g = groups[group]
        for key, label, colour in [("stationary", "Stationary", GREY),
                                   ("physical", "Ensemble", BLUE)]:
            ax.plot(STEPS, g[key + "_mm"], ".-", lw=2, color=colour, label=label)
        ax.set(title=title + f"  (n = {g['plans']})", xlabel="Forecast step", xticks=STEPS)
    ax = grid[1, 1]
    for key, label, colour, style in [
            ("shift", "Shift", RED, ".-"), ("loss", "Command loss", BLUE, ".-"),
            ("shift_control", "Clean for shift", RED, "--"),
            ("loss_control", "Clean for loss", BLUE, "--")]:
        ax.plot(STEPS, groups[key]["physical_mm"], style, lw=2, color=colour, label=label)
    ax.set(title="Intervention and matched clean replay", xlabel="Forecast step", xticks=STEPS)
    for ax in grid.flat:
        ax.set_ylabel("Mean position error (mm)")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=9)
    save(fig, root, "accuracy.png")


def uncertainty(root, groups):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for name, colour, label in [("clean", BLUE, "Clean"), ("contact", TEAL, "Contact"),
                                ("shift", RED, "Shift"), ("loss", GREY, "Command loss")]:
        a.plot(STEPS, [s["rho"] for s in groups[name]["by_age"]], ".-", color=colour,
               lw=2, label=label)
    a.axhline(0, color=INK, lw=.7)
    a.set(xticks=STEPS, xlabel="Forecast step", ylabel="Spearman correlation",
          title="Disagreement and physical error")
    a.legend(frameon=False, fontsize=9, ncol=2)
    values = groups["clean"]["by_age"][-1]["quartile_error_mm"]
    b.bar(np.arange(4), values, color=[BLUE] * 3 + [RED], width=.63)
    for j, v in enumerate(values):
        b.text(j, v + .25, f"{v:.2f}", ha="center", color=INK)
    b.set(title="Clean endpoint error by disagreement", ylabel="Mean error (mm)",
          xlabel="Quartile of ensemble spread", xticks=np.arange(4),
          xticklabels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"], ylim=(0, max(values)*1.17))
    save(fig, root, "disagreement.png")


def trajectories(root, d):
    groups = masks(d)
    errors = measurements(d)
    order = np.flatnonzero(groups["shift"])
    idx = order[np.argsort(errors["physical"][order, -1])[len(order)//2]]
    same = (d["seed"] == d["seed"][idx]) & (d["start"] == d["start"][idx])
    ids = [np.flatnonzero(same & groups[key])[0] for key in ("clean", "shift", "loss")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), height_ratios=(2, 1), sharey="row",
                             gridspec_kw={"hspace": .25, "wspace": .15})
    origin = d["origin"][idx]
    xy = lambda p: (p[..., :2] - origin) * 1000
    forecast = xy(np.vstack((d["state"][idx, :2], d["forecast"][idx, :, :2])))
    actual = xy(d["physical"][ids])
    all_xy = np.vstack((forecast, actual.reshape(-1, 2)))
    center = (all_xy.max(0) + all_xy.min(0))/2
    radius = np.ptp(all_xy, axis=0).max() * .63
    for j, (i, title) in enumerate(zip(ids, ["Clean push", "40 mm lateral shift", "Three commands suppressed"])):
        ax, chart = axes[:, j]
        truth = np.vstack((np.zeros(2), actual[j]))
        ax.plot(*forecast.T, "o--", ms=4, color=BLUE, lw=1.6)
        ax.plot(*truth.T, "o-", ms=4, color=RED, lw=1.6)
        ax.scatter(*forecast[0], marker="s", facecolors="none", s=85, edgecolors=INK, zorder=5)
        ax.set(title=title, xlabel="x (mm)", aspect="equal",
               xlim=center[0]+np.array([-radius, radius]), ylim=center[1]+np.array([-radius, radius]))
        chart.plot(STEPS, errors["physical"][i], ".-", color=TEAL, lw=2)
        chart.set(xticks=STEPS, xlabel="Forecast step", ylim=(0, errors["physical"][ids].max()*1.14))
        if j == 0:
            ax.set_ylabel("y (mm)")
            chart.set_ylabel("Error (mm)")
    title = "Predicted vs. Actual Block Trajectories"
    fig.suptitle(title, y=1.035, fontsize=13, fontweight="bold")
    fig.legend(handles=[Line2D([], [], marker="o", color=RED, label="Simulator"),
                        Line2D([], [], marker="o", color=BLUE, ls="--", label="Ensemble forecast"),
                        Line2D([], [], marker="s", color=INK, ls="", mfc="none", label="Initial visual estimate")],
               loc="upper center", bbox_to_anchor=(.5, 1.01), ncol=3, frameon=False)
    save(fig, root, "trajectories.png", metadata={
        "Title": title,
        "reset_seed": str(d["seed"][idx]),
        "plan_start_step": str(d["start"][idx]),
        "command_interval_ms": "40",
        "horizon_steps": str(H),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    root = parser.parse_args().run
    cfg = json.loads((root / "run.json").read_text())
    groups = json.loads((root / "results.json").read_text())["groups"]
    with np.load(root / "forecasts.npz") as archive:
        data = dict(archive)
    with plt.rc_context({"axes.spines.right": False, "axes.spines.top": False,
                         "axes.edgecolor": "#B3C1CA", "axes.titleweight": "bold",
                         "axes.titlecolor": INK, "axes.grid": True, "axes.axisbelow": True,
                         "grid.color": "#E2E8ED", "axes.titlesize": 11, "axes.titlepad": 11}):
        trajectories(root, data)
        performance(root, cfg, groups)
        uncertainty(root, groups)
    print("Figures saved in", root)


if __name__ == "__main__":
    main()
