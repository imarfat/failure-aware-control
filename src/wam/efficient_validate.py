"""Estimate residual scales, select a common sensitivity and measure serial validation cost."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .adaptive import H
from .adaptive_setup import load_models, starts, write
from .calibrate import stats
from .efficient_setup import controls, residual, settings
from .policy_rollout import CONDITIONS, rollout
from .simulator import Fetch
from .train_policy import runtime


def calibrate(env, cfg, bases, models):
    limits = {}
    for fit, base in bases.items():
        by_size = {}
        for name, size in (("Dense", "three"), ("Single", "one")):
            ctl = residual(base, models, cfg, name)
            errors = [[] for _ in range(H-1)]
            for seed in starts(cfg, "calibration"):
                rollout(env, cfg["simulation"], ctl, seed, "clean")
                for tick in ctl.ticks:
                    if tick.error_mm is not None:
                        errors[tick.age-1].append(tick.error_mm)
            by_size[size] = [max(1., float(np.percentile(values, 95))) for values in errors]
        limits[str(fit)] = by_size
        print("Calibrated", fit, flush=True)
    return limits


def evaluate(env, cfg, groups, names, conditions):
    rows = []
    for fit, group in groups.items():
        for name in names:
            rollout(env, cfg["simulation"], group[name], cfg["warmup"], "clean")
        for j, kind in enumerate(conditions):
            for seed in starts(cfg, "validation"):
                offset = (seed + fit + j) % len(names)
                for name in names[offset:] + names[:offset]:
                    ctl = group[name]
                    r = rollout(env, cfg["simulation"], ctl, seed, kind)
                    rows.append(dict(fit=fit, seed=seed, kind=kind, method=name,
                                     valid=r["valid"], success=r["success"], calls=ctl.calls,
                                     encodes=ctl.encodes, discarded=ctl.discarded,
                                     alarms=sum(bool(x.alarm) for x in getattr(ctl, "ticks", [])),
                                     ms=r["timing"][:, 0].tolist()))
            print("Validated", fit, kind, names, flush=True)
    return rows


def select(cfg, rows):
    # Dense checks expose every eligible plan age. Share the multiplier across
    # cells so changing cadence cannot also change interruption sensitivity.
    grid = []
    for value in cfg["multipliers"]:
        rates = {}
        for name in ("Dense", "Single"):
            group = [r for r in rows if r["method"] == f"{name}-{value}"]
            rates[name] = sum(r["alarms"] for r in group) / sum(r["calls"] for r in group)
        grid.append(dict(multiplier=value, rates=rates, passes=max(rates.values()) < cfg["clean_limit"]))
    choice = next((r for r in grid if r["passes"]), grid[-1])
    return dict(grid=grid, threshold=choice["multiplier"], sensitivity_pass=choice["passes"])


def summarize_validation(cfg, rows):
    invalid = {r["seed"] for r in rows if r["kind"] == "shift" and not r["valid"]}
    table = {}
    for name in dict.fromkeys(r["method"] for r in rows):
        table[name] = {}
        for kind in CONDITIONS:
            group = [r for r in rows if r["method"] == name and r["kind"] == kind
                     and (kind != "shift" or r["seed"] not in invalid)]
            table[name][kind] = stats(group)
    budget = table["Chunk-1"]["clean"]["mean_ms"]
    passes = {n: all(s["mean_ms"] <= budget and s["p95_ms"] <= 40 for s in group.values())
              for n, group in table.items()}
    for n, group in table.items():
        print(n, "holds", [s["successes"] for s in group.values()],
              "ms", [round(s["mean_ms"], 2) for s in group.values()], "budget", passes[n])
    return dict(validation=table, excluded_validation_shifts=sorted(invalid),
                budget_ms=budget, within_cost=passes)


def screening(cfg):
    """Only clean alarm fractions enter selection. Timing here is never scored."""
    runtime(True)
    bases, models = load_models(cfg, "cpu")
    with Fetch(cfg["simulation"]["task"]) as env:
        limits = calibrate(env, cfg, bases, models)
        grid = {fit: {f"{name}-{v}": residual(base, models, cfg, name, limits[str(fit)], v)
                      for name in ("Dense", "Single") for v in cfg["multipliers"]}
                for fit, base in bases.items()}
        clean = evaluate(env, cfg, grid, list(next(iter(grid.values()))), ("clean",))
    return limits, clean


def validate(root, profile):
    cfg = settings(profile) | dict(runtime=runtime(True))
    root.mkdir(parents=True)
    write(root / "manifest.json", cfg)
    if profile == "pilot":
        parts = [screening(cfg)]
    else:
        with ProcessPoolExecutor(max_workers=len(cfg["fits"]), mp_context=get_context("spawn")) as pool:
            parts = list(pool.map(screening, [cfg | {"fits": [f]} for f in cfg["fits"]]))
    limits = {fit: values for by_fit, _ in parts for fit, values in by_fit.items()}
    clean = [r for _, rows in parts for r in rows]
    write(root / "limits.json", limits)
    write(root / "selection.json", clean)
    decision = select(cfg, clean) | dict(limits_mm=limits)
    print(decision["grid"], flush=True)
    bases, models = load_models(cfg, "cpu")
    with Fetch(cfg["simulation"]["task"]) as env:
        groups = controls(cfg, bases, models, limits, decision["threshold"], combined=False)
        names = ["Chunk-1", "Adaptive", "Error-only", "Dense", "Single", "Sparse"]
        rows = evaluate(env, cfg, groups, names, CONDITIONS)
        write(root / "independent.json", rows)
        independent = summarize_validation(cfg, rows)
        write(root / "independent-summary.json", independent)
        groups = controls(cfg, bases, models, limits, decision["threshold"])
        # Repeat the continuous reference in the same timing block as Combined.
        extra = evaluate(env, cfg, groups, ["Chunk-1", "Combined"], CONDITIONS)
        write(root / "combined.json", extra)
        primary = summarize_validation(cfg, [r for r in rows if r["method"] != "Chunk-1"] + extra)
        write(root / ("pilot.json" if profile == "pilot" else "decision.json"), decision | primary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=["pilot", "full"], required=True)
    opts = parser.parse_args()
    validate(opts.out, opts.profile)
