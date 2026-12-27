"""Matched closed-loop scores and one-thread timing for residual replanning."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .adaptive_latency import bench
from .adaptive_metrics import BASELINES, episode, matched, paired, summarize
from .adaptive_setup import read, starts, write
from .adaptive_trials import filename
from .efficient_setup import CELLS, REFERENCE
from .efficient_trials import build, check_run
from .policy import fingerprint
from .policy_rollout import CONDITIONS

NAMES = (*BASELINES, *REFERENCE, *CELLS)
PAIRS = (("Error-only", "Adaptive"), ("Single", "Dense"), ("Sparse", "Dense"),
         *(("Combined", name) for name in NAMES if name != "Combined"))


def collect(root, cfg):
    rows = []
    for seed in starts(cfg, "test"):
        for kind in CONDITIONS:
            event = None
            for fit in cfg["fits"]:
                for name in NAMES:
                    path = root / "test" / filename(fit, seed, kind, name)
                    with np.load(path, allow_pickle=False) as d:
                        row = episode(d, cfg["simulation"], name)
                        identity = (row["fit"], row["seed"], row["kind"], row["method"])
                        if identity != (fit, seed, kind, name):
                            raise ValueError(f"Incorrect trial in {path}")
                        signature = (row["k"], *d["delta"], *d["goal"], *d["block"][0])
                        if event is not None and signature != event:
                            raise ValueError(f"Mismatched reset or disturbance in {path}")
                        event = signature
                        if name in CELLS and row["alarms"] != row["error"]:
                            raise ValueError("Unexpected non-residual interruption")
                        rows.append(row)
    excluded = matched(rows)
    with (root / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(
            k for r in rows for k in r if k != "timing")), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return rows, excluded


def scores(rows, cfg, decision):
    conditions, comparisons = {}, {}
    for kind in CONDITIONS:
        groups = {name: [r for r in rows if r["matched"] and r["kind"] == kind
                         and r["method"] == name] for name in NAMES}
        conditions[kind] = {}
        for name, group in groups.items():
            if not group:
                raise ValueError(f"No matched starts for {kind}")
            report = summarize(group, decision["budget_ms"])
            # Worker contention makes parallel timings unsuitable for deployment.
            for field in ("within_budget", "inference_ms", "mean_ms", "p95_ms", "misses",
                          "loop_p95_ms", "loop_misses"):
                report.pop(field)
            report["holds_by_fit"] = {str(f): sum(r["success"] for r in group if r["fit"] == f)
                                      for f in cfg["fits"]}
            conditions[kind][name] = report
        comparisons[kind] = {}
        for a, b in PAIRS:
            stats = {"final": paired(groups[a], groups[b], "success")}
            if kind in ("shift", "loss"):
                stats["recovery"] = paired(groups[a], groups[b], "recovery_ms")
            comparisons[kind][f"{a} minus {b}"] = stats
    return dict(conditions=conditions, paired=comparisons)


def report(root):
    cfg = check_run(root)
    decision, lock = read(root / "decision.json"), read(root / "test.json")
    for key in ("manifest", "decision"):
        if fingerprint(root / f"{key}.json") != lock[key]:
            raise ValueError("Test configuration changed")
    rows, excluded = collect(root, cfg)
    results = scores(rows, cfg, decision)
    results.update(excluded_shift_seeds=excluded, fits=cfg["fits"], test=cfg["test"],
                   workers=lock["workers"], threshold=decision["threshold"], trials=len(rows))
    write(root / "results.json", results)
    print("Matched shift exclusions", len(excluded), flush=True)
    for name in NAMES:
        print(name, [results["conditions"][k][name]["successes"] for k in CONDITIONS])
    cases = {kind: [seed for seed in starts(cfg, "test")
                    if kind != "shift" or seed not in excluded][:12] for kind in CONDITIONS}
    timing, raw = bench(root, cfg, decision, cases, "cpu", NAMES, build)
    for kind, seeds in cases.items():
        for name in NAMES:
            calls = [r["calls"] for r in rows if r["kind"] == kind and r["method"] == name
                     and r["seed"] in seeds]
            if timing["conditions"][kind][name]["calls"] != float(np.mean(calls)):
                raise ValueError(f"Replay plan count mismatch for {kind}, {name}")
    np.savez_compressed(root / "latency-cpu.npz", **raw)
    write(root / "latency.json", timing | {"cases": cases})


def demonstrations(root):
    from .adaptive_report import examples, movie

    task = read(root / "manifest.json")["simulation"]["task"]
    pair = ("Chunk-1", "Combined")
    chosen = examples(root, pair)
    for outcome, meta in chosen.items():
        movie(root, task, meta, outcome, pair=pair, show_checks=True,
              labels=("Continuous replanning", "Single model  /  Sparse checks"))
    write(root / "examples.json", chosen)


def chart(root):
    """Render the published summaries without loading traces or checkpoints."""
    import matplotlib.pyplot as plt

    table = read(root / "results.json")["conditions"]
    timing = read(root / "latency.json")["conditions"]["shift"]
    labels = ["Single-step BC", "Every 8", "Every 4", "Every 2", "Continuous",
              "Adaptive", "Error-only", "Dense", "Single", "Sparse", "Combined"]
    dark, teal, grey, blue = "#153451", "#007669", "#698096", "#32648e"
    colors = [teal if n == "Combined" else blue if n in CELLS else grey for n in NAMES]
    y = np.arange(len(NAMES))
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.2))
    fig.subplots_adjust(left=.15, right=.985, bottom=.13, top=.80, wspace=.13)
    for ax, title, values, min_top in zip(
            axes[:2], ("Clean final holds (%)", "Shifted final holds (%)"),
            ([table[k][n]["success_pct"] for n in NAMES] for k in ("clean", "shift")),
            (100, 25)):
        ax.set_title(title, fontsize=11, weight="bold", color=dark, pad=12)
        ax.set_xlim(0, max(min_top, max(values)*1.21))
        ax.barh(y, values, height=.46, color=colors)
    ax = axes[2]
    values = [timing[n]["inference_ms"] for n in NAMES]
    ax.set_title("Shift inference (ms / episode)", fontsize=11, weight="bold", color=dark, pad=12)
    ax.set_xlim(0, max(values)*1.23)
    ax.barh(y, values, height=.46, color=colors)
    for ax in axes:
        ax.set_ylim(len(NAMES)-.45, -.55)
        ax.set_yticks(y, labels if ax is axes[0] else [""]*len(y))
        ax.tick_params(length=0, pad=7, labelsize=10, colors=dark)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=.7, color="#e0e8ec")
        ax.axhline(4.5, color="#c0cdd6", lw=.85)
        ax.axhline(6.5, color="#c0cdd6", lw=.85)
        ax.axhspan(9.55, 10.45, color="#e2f5ef", zorder=-1)
        for i, bar in enumerate(ax.containers[0]):
            value = bar.get_width()
            ax.annotate(f"{value:.1f}", (value, i), xytext=(5, 0), textcoords="offset points",
                        fontsize=9.5, color=dark, va="center", weight="bold" if i == 10 else "normal")
    axes[0].get_yticklabels()[-1].set_weight("bold")
    count = table["shift"]["Combined"]["episodes"]
    clean = table["clean"]["Combined"]["episodes"]
    n = timing["Combined"]["episodes"]
    fig.text(.028, .925, "Replanning performance and CPU inference cost", weight="bold",
             fontsize=16, color=dark)
    fig.text(.028, .875, f"{clean} clean trials and {count} matched displacements per controller"
             f"     /     40 mm lateral shift     /     {n} serial timing replays per controller",
             fontsize=10.4, color=grey)
    fig.text(.028, .025, "Dense and sparse use three models. Single and combined use one."
             "   Sparse and combined check the plan after commands 2, 4 and 6.",
             color=grey, fontsize=10.)
    fig.savefig(root / "benchmark.png", dpi=170, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--chart-only", action="store_true")
    args = parser.parse_args()
    if not args.chart_only:
        report(args.run)
        demonstrations(args.run)
    chart(args.run)
