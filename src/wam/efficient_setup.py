"""Disjoint reset partitions, frozen reference controls and residual ablations."""
from pathlib import Path
import tomllib

from .adaptive import ALL, ERROR, H
from .adaptive_setup import configuration, monitor, read, starts
from .efficient import Residual

# Each cell specifies (one model, sparse monitoring).
CELLS = {"Dense": (False, False), "Single": (True, False),
         "Sparse": (False, True), "Combined": (True, True)}
REFERENCE = {"Adaptive": ALL, "Error-only": ERROR}


def check_design(spec):
    grid = spec["multipliers"]
    if not grid or sorted(set(grid)) != grid or min(grid) <= 0 or not 0 < spec["clean_limit"] < 1:
        raise ValueError("Invalid sensitivity grid or interruption cap")
    if spec["warmup"] < 9100:
        raise ValueError("Warm-up must follow the reference experiments")
    seen = {spec["warmup"]}
    for group, splits in (("pilot", ("calibration", "validation")),
                          ("full", ("calibration", "validation", "test"))):
        for split in splits:
            seeds = starts(spec[group], split)
            if not seeds or seeds.start < 10000 or seen.intersection(seeds):
                raise ValueError("Empty, reused or overlapping reset partition")
            seen.update(seeds)


def settings(profile):
    spec = tomllib.loads(Path("configs/efficient.toml").read_text())
    check_design(spec)
    cfg = configuration("reference" if profile == "pilot" else "full")
    cfg.pop("test")
    cfg.update(spec[profile], profile=profile, warmup=spec["warmup"],
               ages=spec["monitor_ages"], multipliers=spec["multipliers"],
               clean_limit=spec["clean_limit"], forward_seed=spec["forward_seed"])
    seeds = read(Path(cfg["dynamics"]) / "run.json")["seeds"]
    cfg["single_index"] = seeds.index(cfg["forward_seed"])
    ref = read("docs/adaptive-cpu/decision.json")
    cfg["reference_rule"] = {key: ref[key] for key in ("threshold", "limits_mm")}
    return cfg


def residual(base, models, cfg, name, limits=None, threshold=float("inf")):
    single, sparse = CELLS[name]
    chunk = base["Chunk-8"]
    return Residual(chunk.encoder, chunk.policy,
                    [models[cfg["single_index"]]] if single else models,
                    cfg["ages"] if sparse else range(2, H),
                    limits["one" if single else "three"] if limits else None, threshold)


def controls(cfg, bases, models, limits, threshold, combined=True):
    groups = {}
    ref = cfg["reference_rule"]
    for fit, base in bases.items():
        group = dict(base)
        for name, enabled in REFERENCE.items():
            group[name] = monitor(base, models, ref["limits_mm"][str(fit)], ref["threshold"], enabled)
        for name in CELLS:
            if name != "Combined" or combined:
                group[name] = residual(base, models, cfg, name, limits[str(fit)], threshold)
        groups[fit] = group
    return groups
