"""Paired, reset-level analysis of recorded closed-loop experiments."""
from pathlib import Path
import argparse
import csv

import numpy as np

from .adaptive import ERROR, SPREAD, STALL, VARIANTS
from .adaptive_setup import read, starts, write
from .adaptive_trials import filename
from .policy import fingerprint
from .policy_rollout import CONDITIONS

BASELINES = ("BC", "Chunk-8", "Chunk-4", "Chunk-2", "Chunk-1")
NAMES = (*BASELINES, *VARIANTS)
PERIOD = 40


def recovery(distance, k, task):
    inside = np.asarray(distance)[k:] <= task["tolerance"]
    for j in range(len(inside) - task["hold"] + 1):
        if inside[j:j + task["hold"]].all():
            return j * PERIOD
    return None


def detection(alarms, k, kind, duration):
    # A missing command at k can first affect the observation at k+1.
    first = k + int(kind == "loss")
    window = duration if kind == "occlusion" else 4
    indices = np.flatnonzero(alarms[first:first + window])
    return int(indices[0]) * PERIOD if len(indices) else None


def episode(d, sim, name):
    k, kind = int(d["k"]), str(d["kind"])
    row = {key: d[key].item() for key in ("seed", "fit", "kind", "method", "k", "valid",
           "contact", "success", "calls", "encodes", "discarded", "final_mm")}
    row["recovery_ms"] = recovery(d["distance"], k, sim["task"]) if kind in ("shift", "loss") else None
    row["timing"] = d["timing"]
    row["inference_ms"] = float(row["timing"][:, 0].sum())
    if name in VARIANTS or "alarm" in d:
        alarms = d["alarm"]
        assert row["discarded"] == int(d["dropped"].sum())
        row.update(alarms=int(np.count_nonzero(alarms)),
                   error=int(np.count_nonzero(alarms & ERROR)),
                   spread=int(np.count_nonzero(alarms & SPREAD)),
                   stall=int(np.count_nonzero(alarms & STALL)),
                   pre_event=int(np.count_nonzero(alarms[:k])) if kind != "clean" else 0,
                   delay_ms=detection(alarms, k, kind, sim["disturbance"]["duration"])
                   if kind != "clean" else None)
    return row


def matched(rows):
    invalid = {r["seed"] for r in rows if r["kind"] == "shift" and not r["valid"]}
    for r in rows:
        r["matched"] = r["kind"] != "shift" or r["seed"] not in invalid
    return sorted(invalid)


def median(values):
    return float(np.median(values)) if values else None


def cost(times, budget):
    return dict(inference_ms=float(times.sum(1).mean()), mean_ms=float(times.mean()),
                p95_ms=float(np.percentile(times, 95)), misses=int((times > PERIOD).sum()),
                within_budget=bool(times.sum(1).mean() <= budget and np.percentile(times, 95) <= PERIOD))


def summarize(rows, budget):
    n = len(rows)
    if n == 0:
        return {"episodes": 0}
    kind = rows[0]["kind"]
    times = np.stack([r["timing"] for r in rows])
    successes = sum(r["success"] for r in rows)
    out = dict(episodes=n, successes=successes, success_pct=100 * successes / n,
               final_median_mm=median([r["final_mm"] for r in rows]),
               loop_p95_ms=float(np.percentile(times[:, :, 3], 95)),
               loop_misses=int((times[:, :, 3] > PERIOD).sum()), **cost(times[:, :, 0], budget))
    for key in ("calls", "encodes", "discarded"):
        out[key] = sum(r[key] for r in rows) / n
    if kind in ("shift", "loss"):
        times = [r["recovery_ms"] for r in rows if r["recovery_ms"] is not None]
        out.update(recovered=len(times), recovery_pct=100 * len(times) / n,
                   median_recovery_ms=median(times))
    if "alarms" in rows[0]:
        total = sum(r["alarms"] for r in rows)
        out.update(alarms=total, plans=sum(r["calls"] for r in rows),
                   episodes_with_alarm=sum(r["alarms"] > 0 for r in rows),
                   causes={k: sum(r[k] for r in rows) for k in ("error", "spread", "stall")})
        out["early_plan_pct"] = 100 * total / out["plans"]
        if kind != "clean":
            delays = [r["delay_ms"] for r in rows if r["delay_ms"] is not None]
            out.update(pre_event_alarms=sum(r["pre_event"] for r in rows))
            if kind == "occlusion":
                out.update(mask_false_episodes=len(delays), mask_false_pct=100 * len(delays) / n)
            else:
                out.update(detected=len(delays), missed=n-len(delays), detection_pct=100 * len(delays) / n,
                           median_delay_ms=median(delays), mean_delay_ms=float(np.mean(delays)) if delays else None)
    return out


def paired(a, b, key):
    # Positive differences favour the full controller. Resample entire resets.
    def scores(group):
        return {(r["seed"], r["fit"]): float(r[key] if key == "success" else r[key] is not None)
                for r in group}
    left, right = scores(a), scores(b)
    if left.keys() != right.keys():
        raise ValueError("Unmatched test cases")
    if not left:
        return None
    by_reset = {}
    for pair in left:
        by_reset.setdefault(pair[0], []).append(left[pair] - right[pair])
    delta = np.array([100 * np.mean(v) for v in by_reset.values()])
    boot = np.random.default_rng(42).choice(delta, size=(2000, len(delta))).mean(1)
    return dict(delta_pp=float(delta.mean()), ci95_pp=np.percentile(boot, [2.5, 97.5]).tolist())


def analyze(root):
    cfg, decision, lock = [read(root / f"{n}.json") for n in ("manifest", "decision", "test")]
    for name in ("manifest", "decision"):
        if fingerprint(root / f"{name}.json") != lock[name]:
            raise ValueError("Test settings changed")
    rows = []
    for fit in cfg["fits"]:
        for seed in starts(cfg, "test"):
            for kind in CONDITIONS:
                for name in NAMES:
                    path = root / "test" / filename(fit, seed, kind, name)
                    with np.load(path, allow_pickle=False) as d:
                        row = episode(d, cfg["simulation"], name)
                    if (row["fit"], row["seed"], row["kind"], row["method"]) != (fit, seed, kind, name):
                        raise ValueError(f"Incorrect trace {path}")
                    rows.append(row)
    invalid = matched(rows)
    report = dict(excluded_shift_seeds=invalid, workers=lock["workers"], runtime=cfg["runtime"],
                  fits=cfg["fits"], test=cfg["test"], threshold=decision["threshold"],
                  feasible=decision["feasible"], budget_ms=decision["budget_ms"],
                  fixed=decision["fixed"], conditions={}, paired={}, shift_by_contact={})
    report["by_fit"] = {}
    for kind in CONDITIONS:
        groups = {name: [r for r in rows if r["matched"] and r["kind"] == kind and r["method"] == name]
                  for name in NAMES}
        report["conditions"][kind] = {n: summarize(g, decision["budget_ms"]) for n, g in groups.items()}
        report["by_fit"][kind] = {}
        for n, group in groups.items():
            report["by_fit"][kind][n] = {}
            for fit in cfg["fits"]:
                subset = [r for r in group if r["fit"] == fit]
                report["by_fit"][kind][n][fit] = {
                    "episodes": len(subset), "successes": sum(r["success"] for r in subset)}
        keys = ["success"] + (["recovery_ms"] if kind in ("shift", "loss") else [])
        report["paired"][kind] = {n: {("recovery" if k == "recovery_ms" else k):
                                       paired(groups["Adaptive"], g, k) for k in keys}
                                   for n, g in groups.items() if n != "Adaptive"}
        if kind == "shift":
            for name, group in groups.items():
                report["shift_by_contact"][name] = {
                    str(c): summarize([r for r in group if r["contact"] == c], decision["budget_ms"])
                    for c in (True, False)}
    if lock["workers"] > 1:
        # Worker contention affects timing. Gate selection only on serial validation.
        for table in [*report["conditions"].values(), *report["shift_by_contact"].values()]:
            for group in table.values():
                group.pop("within_budget", None)
    with (root / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(
            k for r in rows for k in r if k != "timing")), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    write(root / "results.json", report)
    print("Matched shift exclusions:", len(invalid))
    for name in NAMES:
        print(name, *(report["conditions"][k][name].get("success_pct") for k in CONDITIONS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    analyze(parser.parse_args().run)
