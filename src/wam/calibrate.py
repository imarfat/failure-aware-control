"""Estimate age-specific scales, then validate compute and clean interruption limits."""
import argparse
from pathlib import Path

import numpy as np

from .adaptive import ALL, H
from .adaptive_setup import configuration, load_models, monitor, starts, write
from .policy_rollout import CONDITIONS, rollout
from .simulator import Fetch
from .train_policy import runtime

# JSON null represents infinity in the candidate grid.
GRID = (1., 1.5, 2., 3., None)


def quantiles(ticks):
    limits, counts = [], []
    for age in range(1, H):
        pairs = [(r.error_mm, r.spread_mm) for r in ticks if r.age == age]
        if not pairs:
            raise ValueError(f"No calibration observations at age {age}")
        limits.append(np.maximum(1., np.percentile(pairs, 95, axis=0)).tolist())
        counts.append(len(pairs))
    return limits, counts


def scales(env, cfg, bases, models):
    limits, counts, records = {}, {}, []
    for fit, base in bases.items():
        ctl = monitor(base, models)
        ticks = []
        for seed in starts(cfg, "calibration"):
            rollout(env, cfg["simulation"], ctl, seed, "clean")
            ticks.extend(ctl.ticks)
            records.extend((fit, seed, t, r.age, r.error_mm, r.spread_mm)
                           for t, r in enumerate(ctl.ticks) if 1 <= r.age < H)
        limits[str(fit)], counts[str(fit)] = quantiles(ticks)
        print("Calibration complete for policy", fit, flush=True)
    return limits, counts, records


def stats(rows):
    if not rows:
        raise ValueError("No matched validation starts")
    times = np.stack([r["ms"] for r in rows])
    return dict(n=len(rows), successes=sum(r["success"] for r in rows),
                alarms=sum(r["alarms"] for r in rows), plans=sum(r["calls"] for r in rows),
                mean_ms=float(times.sum(1).mean()), p95_ms=float(np.percentile(times, 95)))


def select(tables, budget):
    def passes(table):
        return all(s["mean_ms"] <= budget and s["p95_ms"] <= 40 for s in table.values())

    candidates = []
    for i, threshold in enumerate(GRID):
        table = tables[f"candidate-{i}"]
        clean = table["clean"]
        rate = clean["alarms"] / clean["plans"]
        candidates.append(dict(threshold=threshold, clean_rate=rate, within_cost=passes(table),
                               feasible=rate < .1 and passes(table)))
    choice = next((r for r in candidates if r["feasible"]), None)
    if choice is None:
        # Prespecified diagnostic, never counted as a budget-compliant selection.
        choice = next((r for r in candidates if r["clean_rate"] < .1 and r["threshold"] is not None),
                      candidates[1])
    fixed = [n for n in ("Chunk-8", "Chunk-4", "Chunk-2") if passes(tables[n])]

    def rank(name):
        disturbed = [s for kind, s in tables[name].items() if kind != "clean"]
        return (sum(s["successes"] for s in disturbed) / sum(s["n"] for s in disturbed),
                -sum(s["mean_ms"] for s in disturbed))

    return dict(threshold=choice["threshold"], feasible=choice["feasible"],
                candidates=candidates, budget_ms=budget, fixed=max(fixed, key=rank, default=None))


def validate(env, cfg, bases, models, limits):
    rows = []
    for fit, base in bases.items():
        methods = {n: base[n] for n in ("Chunk-1", "Chunk-2", "Chunk-4", "Chunk-8")}
        for i, value in enumerate(GRID):
            methods[f"candidate-{i}"] = monitor(base, models, limits[str(fit)], value, ALL)
        for ctl in methods.values():
            rollout(env, cfg["simulation"], ctl, cfg["warmup"], "clean")
        names = list(methods)
        for j, kind in enumerate(CONDITIONS):
            for seed in starts(cfg, "validation"):
                offset = (seed + fit + j) % len(names)
                for name in names[offset:] + names[:offset]:
                    ctl = methods[name]
                    r = rollout(env, cfg["simulation"], ctl, seed, kind)
                    rows.append(dict(fit=fit, seed=seed, kind=kind, method=name,
                                     valid=r["valid"], success=r["success"], calls=ctl.calls,
                                     alarms=sum(bool(x.alarm) for x in getattr(ctl, "ticks", [])),
                                     ms=r["timing"][:, 0].tolist()))
            print("Validated", fit, kind, flush=True)
    excluded = {r["seed"] for r in rows if not r["valid"]}
    tables = {n: {k: stats([r for r in rows if r["method"] == n and r["kind"] == k
                            and (k != "shift" or r["seed"] not in excluded)])
                  for k in CONDITIONS} for n in names}
    decision = select(tables, tables["Chunk-1"]["clean"]["mean_ms"])
    return decision | dict(validation=tables, excluded_validation_shifts=sorted(excluded)), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=["reference", "full"], default="reference")
    parser.add_argument("--cpu-reference", action="store_true")
    args = parser.parse_args()
    info = runtime(args.cpu_reference)
    cfg = configuration(args.profile) | dict(runtime=info)
    bases, models = load_models(cfg, info["device"])
    root = args.out
    root.mkdir(parents=True)
    write(root / "manifest.json", cfg)
    with Fetch(cfg["simulation"]["task"]) as env:
        limits, counts, records = scales(env, cfg, bases, models)
        np.savetxt(root / "calibration.csv", records, delimiter=",", comments="",
                   header="fit,seed,t,age,error_mm,spread_mm", fmt=["%d"]*4 + ["%.12g"]*2)
        decision, rows = validate(env, cfg, bases, models, limits)
    write(root / "validation.json", rows)
    write(root / "decision.json", decision | dict(limits_mm=limits, counts=counts))
    print({k: decision[k] for k in ("budget_ms", "threshold", "feasible", "fixed", "candidates")})


if __name__ == "__main__":
    main()
