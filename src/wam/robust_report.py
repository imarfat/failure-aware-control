"""Verify matching, estimate paired effects, and render the frozen benchmark."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .adaptive_metrics import median, paired, recovery
from .adaptive_setup import read, starts, write
from .recovery_report import render
from .robust_diagnosis import settings
from .robust_test import freeze
from .robust_trials import sibling, verify_trials
from .config import load
from .experiment import read_record
from .traces import validate_trace

LABELS = {"parent": "Prior recovery policy", "expertfit": "Expert rollouts only",
          "continuous": "DAgger, continuous", "history": "DAgger, longer history",
          "eight": "Every 8", "four": "Every 4", "two": "Every 2",
          "dense": "Adaptive, 8-step cap", "burst": "Adaptive, 4-step cap"}
CONTRASTS = (("continuous", "parent"), ("continuous", "expertfit"), ("history", "continuous"),
             ("burst", "continuous"), ("burst", "two"), ("burst", "four"), ("burst", "dense"))


def trace(root, name, fit, seed, pulse):
    return root / "test" / f"{name}-{fit}-{seed}-{int(pulse)}.npz"


def score(record, task, disturbance=None, force_n=50.):
    sim = dict(task=task, disturbance=disturbance or load()["disturbance"])
    validate_trace(record, sim, force_n=force_n)
    r = {k: record[k].item() for k in ("fit", "seed", "method", "kind", "success", "k",
                                       "calls", "encodes", "discarded", "final_mm", "lateral_mm")}
    start = r["k"] + 1
    alarms = record["alarm"] if "alarm" in record else np.zeros(task["horizon"], bool)
    renewals = np.ones(task["horizon"], bool)
    if "age" in record:
        renewals[:-1] = record["age"][1:] == 1
    r["alarms"] = int(alarms.sum())
    if r["kind"] == "pulse":
        r["recovery_ms"] = recovery(record["distance"], start, task)
        hits = np.flatnonzero(alarms[start:start+4])
        r["alarm_ms"] = int(hits[0])*40 if len(hits) else None
        updates = np.flatnonzero(renewals[start:-1])
        r["renewal_ms"] = int(updates[0])*40 if len(updates) else None
    return r


def summarize(group):
    n = len(group)
    out = dict(n=n, holds=sum(r["success"] for r in group),
               by_fit={str(s): sum(r["success"] for r in group if r["fit"] == s)
                       for s in sorted({r["fit"] for r in group})},
               alarms=sum(r["alarms"] for r in group), plans=sum(r["calls"] for r in group),
               discards=sum(r["discarded"] for r in group)/n,
               encodes=sum(r["encodes"] for r in group)/n,
               median_final_mm=median([r["final_mm"] for r in group]))
    if group[0]["kind"] == "pulse":
        for key in ("recovery_ms", "alarm_ms", "renewal_ms"):
            values = [r[key] for r in group if r[key] is not None]
            out[key] = dict(n=len(values), median=median(values),
                            mean=float(np.mean(values)) if values else None)
        out["timely_and_hold"] = sum(r["alarm_ms"] is not None and r["success"] for r in group)
        out["no_alarm_and_hold"] = sum(not r["alarms"] and r["success"] for r in group)
        out["lateral_mm"] = np.percentile([r["lateral_mm"] for r in group], [10, 50, 90]).tolist()
    return out


def evaluate(root):
    spec, cfg = settings()
    lock = freeze(root)
    if verify_trials(root, "test", spec, cfg, "test")["specs"] != lock["specs"]:
        raise ValueError("Trial list changed")
    rows = []
    for seed in starts(spec, "test"):
        signature = force = None
        for fit in spec["seeds"]:
            for name in LABELS:
                for pulse in (False, True):
                    d = read_record(trace(root, name, fit, seed, pulse), root/"test/settings.json")
                    r = score(d, cfg["simulation"]["task"], cfg["simulation"]["disturbance"],
                              cfg["experiment"]["force_n"])
                    identity = (r["fit"], r["seed"], r["method"], r["kind"])
                    if identity != (fit, seed, name, "pulse" if pulse else "clean"):
                        raise ValueError("Trial identity mismatch")
                    k = r["k"]
                    key = (k, *d["goal"], *d["block"][0], *d["grip"][0])
                    if signature is not None and key != signature:
                        raise ValueError("Start or pulse time mismatch")
                    signature = key
                    if pulse:
                        if force is None:
                            force = d["force"]
                        np.testing.assert_array_equal(force, d["force"])
                        np.testing.assert_allclose(np.linalg.norm(force), 50.)
                        np.testing.assert_allclose(force @ (d["goal"]-d["block"][0,:2]), 0., atol=1e-8)
                        np.testing.assert_allclose(before, d["block"][:k+1], rtol=0, atol=1e-8)
                    else:
                        before = d["block"][:k+1]
                        if np.any(d["force"]):
                            raise ValueError("Unexpected clean force")
                    rows.append(r)
    result = dict(episodes=len(rows), reference=read(root / "test-expert.json"),
                  conditions={}, differences={})
    for kind in ("clean", "pulse"):
        groups = {name: [r for r in rows if r["kind"] == kind and r["method"] == name] for name in LABELS}
        result["conditions"][kind] = {n: summarize(g) for n, g in groups.items()}
        result["differences"][kind] = {}
        for a, b in CONTRASTS:
            out = {"final": paired(groups[a], groups[b], "success")}
            if kind == "pulse":
                out["recovery"] = paired(groups[a], groups[b], "recovery_ms")
            result["differences"][kind][f"{a} minus {b}"] = out
    with (root / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    write(root / "results.json", result)
    return rows, result


def training(root):
    spec, _ = settings()
    other = sibling(root, "expert")
    sync = sibling(root, "sync")
    trials = {tag: read(root / tag / "scores.json") for tag in ("v1","v2","v3","memory","cadence","adaptive")}
    trials["expertfit"] = read(other / "v3/scores.json")
    trials["sync"] = read(sync / "v1/scores.json")
    write(root / "validation.json", trials)
    models = {}
    for key, folder, variant in (("aligned", root, "aligned"), ("history", root, "history"),
                                 ("expertfit", other, "aligned")):
        models[key] = [[read(folder/f"r{i}/{variant}-{fit}.json") for fit in spec["seeds"]]
                       for i in range(1, spec["rounds"]+1)]
    rounds = []
    for i in range(1, spec["rounds"]+1):
        switches, pulse, success = [], 0, 0
        for path in sorted((root / f"r{i}/samples").glob("*.npz")):
            with np.load(path) as d:
                switches.append(int(d["switch"]))
                pulse += int(d["pulse"])
                success += int(d["held"])
        rounds.append(dict(episodes=len(switches), pulse=pulse, learner_ticks=sum(switches),
                           mixed_rollout_holds=success))
    write(root / "training.json", dict(rounds=rounds, models=models))


def chart(root, results):
    times = read(root / "latency.json")["pulse"]
    labels = list(LABELS.values())
    clean, pulse = results["conditions"].values()
    values = [[100*g[n]["holds"]/g[n]["n"] for n in LABELS] for g in (clean, pulse)]
    values.append([times[n]["episode_ms"] for n in LABELS])
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.2), layout="constrained", sharey=True)
    colors = ["#00786D" if n in ("burst", "continuous") else "#496984" for n in LABELS]
    for ax, data, title, cutoff in zip(axes, values, ("Clean holds (%)", "Pulse holds (%)",
                                                      "Pulse CPU time (ms / episode)"), (90, 60, None)):
        bars = ax.barh(np.arange(len(data)), data, color=colors, height=.54)
        ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=9)
        ax.set_yticks(np.arange(len(data)), labels)
        ax.set_title(title, fontsize=11, weight="bold", pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.2)
        ax.set_xlim(0, 119 if cutoff else max(data)*1.25)
        if cutoff:
            ax.set_xticks([0,25,50,75,100])
            ax.axvline(cutoff, ls="--", color="#B64D2A", lw=1.1, zorder=0)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
        for y in (3.5, 6.5):
            ax.axhline(y, color="#C9D7DD", lw=.9)
    axes[0].invert_yaxis()
    fig.suptitle("Manipulation success and deployment cost", weight="bold", fontsize=15)
    fig.supxlabel("Dashed lines mark success objectives. CPU time excludes simulation and rendering.",
                  fontsize=10)
    fig.savefig(root / "benchmark.png", dpi=170)
    plt.close(fig)


def movies(root, rows):
    _, cfg = settings()
    task = cfg["simulation"]["task"]
    pulse = {(r["seed"], r["fit"], r["method"]): r for r in rows if r["kind"] == "pulse"}
    chosen = {}
    for key, win in (("gain", True), ("loss", False)):
        candidates = [(r["alarm_ms"] is None, seed, fit)
                      for (seed, fit, name), r in pulse.items()
                      if name == "burst" and r["success"] == win
                      and pulse[seed, fit, "two"]["success"] != win]
        if not candidates:
            continue
        _, seed, fit = min(candidates)
        records, views = [], []
        for method in ("two", "burst"):
            path = trace(root, method, fit, seed, True)
            records.append(read_record(path, root/"test/settings.json"))
            views.append(render(records[-1], task))
        k = int(records[0]["k"])
        chosen[key] = dict(seed=seed, fit=fit, k=k, force=records[0]["force"].tolist(),
                           final_mm=[float(d["final_mm"]) for d in records])
        frames = []
        font = ImageFont.load_default(size=17)
        for t in range(task["horizon"]+1):
            img = Image.new("RGB", (880, 476), "#101E2E")
            pen = ImageDraw.Draw(img)
            accent = "#FFBC77" if k <= t <= k+1 else "#D5E4F0"
            pen.text((16, 12), f"50 N lateral pulse   /   40 ms at step {k}", font=font, fill=accent)
            pen.text((565, 12), f"Reset {seed}      Step {t:02d} / 50     0.5x", font=font, fill="white")
            for idx, (name, x) in enumerate((("Fixed interval   /   2 commands", 16),
                                            ("Adaptive   /   4-command cap", 448))):
                d = records[idx]
                pen.text((x, 48), name, fill="#7BE7C6" if idx else "#DFE9F3", font=font)
                img.paste(views[idx][t], (x, 77))
                pen.text((x, 385), f"Goal distance    {1000*d['distance'][t]:.1f} mm", font=font, fill="white")
                hits = np.flatnonzero(d["alarm"][:t+1])
                note = "Fixed schedule" if idx == 0 else "Monitoring"
                if len(hits):
                    note = f"Alarm at {hits[-1]}   /   " + ("Continuous control" if t < hits[-1]+8 else "Monitoring")
                if t == task["horizon"]:
                    note = "Final hold" if d["success"] else "Failed hold"
                pen.text((x, 415), note, fill="#AEC9DC", font=font)
            pen.line((16, 455, 864, 455), fill="#48637D", width=4)
            pen.line((16, 455, 16+848*t/50, 455), fill="#7BE7C6", width=4)
            pen.line((16+848*k/50, 445, 16+848*k/50, 465), fill="#FFBC77", width=3)
            for hit in hits:
                x = 16+848*hit/50
                pen.ellipse((x-5,450,x+5,460), fill="white")
            frames.append(img)
        frames[0].save(root / f"pulse-{key}.gif", save_all=True, append_images=frames[1:],
                       duration=[80]*(len(frames)-1)+[1200], loop=0)
    write(root / "examples.json", chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    rows, results = evaluate(args.root)
    training(args.root)
    chart(args.root, results)
    movies(args.root, rows)
