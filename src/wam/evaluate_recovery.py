"""Matched CPU trials of parent and recovery-aware policies with a physical force pulse."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from .adaptive_metrics import detection, median, paired, recovery
from .adaptive_setup import load_models, read, starts, write
from .adaptive_trials import filename
from .policy import Controller, fingerprint
from .recovery_data import Push, dense, execute, source_config
from .config import load
from .experiment import freeze_inputs, read_record, save_record
from .traces import validate_trace
from .train_policy import runtime

MODES = ("Dense", "Every-4", "Continuous")
NAMES = tuple(prefix + mode for mode in MODES for prefix in ("Base-", "Recovery-")) + ("Continued-Dense",)


def groups(cfg, folder):
    runtime(True)
    bases, models = load_models(cfg, "cpu")
    result = {}
    for fit, base in bases.items():
        old = base["Chunk-8"]
        result[fit] = {}
        for prefix, directory in (("Base-", None), ("Recovery-", folder),
                                  ("Continued-", folder / "continued")):
            policy = old.policy
            if directory is not None:
                train = read(directory / "training.json")
                path = directory / f"s{fit}-h8/best.pt"
                if fingerprint(path) != train["fits"][str(fit)]["sha256"]:
                    raise ValueError("Trained checkpoint changed")
                ck = torch.load(path, weights_only=True, map_location="cpu")
                parent = str(Path(cfg["policies"]) / f"s{fit}-h8/best.pt")
                if ck["seed"] != fit or ck["parent_sha256"] != cfg["hashes"][parent]:
                    raise ValueError("Mismatched policy pair")
                policy = deepcopy(old.policy)
                policy.load_state_dict(ck["model"])
            wrapped = {"Chunk-8": Controller(old.encoder, policy, 8)}
            result[fit][prefix+"Dense"] = dense(wrapped, models, cfg, fit)
            if prefix != "Continued-":
                result[fit][prefix+"Every-4"] = Controller(old.encoder, policy, 4)
                result[fit][prefix+"Continuous"] = Controller(old.encoder, policy, 1)
    return result


def trials(args):
    folder, cfg, split, seeds = args
    controllers = groups(cfg, folder)
    with Push(cfg["simulation"]) as env:
        for i, seed in enumerate(seeds):
            for fit, controls in controllers.items():
                for pulse in (False, True):
                    kind = "pulse" if pulse else "clean"
                    offset = (seed + fit + int(pulse)) % len(NAMES)
                    for name in NAMES[offset:] + NAMES[:offset]:
                        path = folder / split / filename(fit, seed, kind, name)
                        lock = folder/f"{split}-lock.json"
                        if path.exists():
                            read_record(path, lock)
                            continue
                        row = execute(env, cfg, controls[name], seed, pulse)
                        save_record(path, lock, **row, fit=fit, method=name)
            if i % 4 == 0:
                print("Recorded reset", seed, flush=True)


def score(d, task, disturbance=None, force_n=50.):
    sim = dict(task=task, disturbance=disturbance or load()["disturbance"])
    validate_trace(d, sim, force_n=force_n)
    row = {key: d[key].item() for key in ("seed", "fit", "kind", "method", "success", "k",
           "calls", "encodes", "discarded", "final_mm", "contact", "lateral_mm")}
    k = row["k"]
    pulse = row["kind"] == "pulse"
    row["recovery_ms"] = recovery(d["distance"], k+1, task) if pulse else None
    row["alarms"] = int(np.count_nonzero(d["alarm"])) if "alarm" in d else 0
    row["delay_ms"] = detection(d["alarm"], k+1, "pulse", 4) if pulse and "alarm" in d else None
    return row


def summary(rows):
    n = len(rows)
    out = dict(n=n, holds=sum(r["success"] for r in rows),
               by_fit={str(f): sum(r["success"] for r in rows if r["fit"] == f)
                       for f in sorted({r["fit"] for r in rows})},
               final_mm=median([r["final_mm"] for r in rows]),
               plans=sum(r["calls"] for r in rows), alarms=sum(r["alarms"] for r in rows),
               discards=sum(r["discarded"] for r in rows)/n)
    if rows[0]["kind"] == "pulse":
        times = [r["recovery_ms"] for r in rows if r["recovery_ms"] is not None]
        delays = [r["delay_ms"] for r in rows if r["delay_ms"] is not None]
        out.update(recovered=len(times), recovery_ms=median(times),
                   lateral_mm_p10_p50_p90=np.percentile([r["lateral_mm"] for r in rows],
                                                       [10, 50, 90]).tolist())
        if rows[0]["method"].endswith("Dense"):
            out.update(detected=len(delays), median_delay_ms=median(delays))
    return out


def analyze(folder, cfg, split):
    rows = []
    for seed in starts(cfg["experiment"], split):
        signature = None
        for fit in cfg["fits"]:
            for name in NAMES:
                for kind in ("clean", "pulse"):
                    d = read_record(folder/split/filename(fit, seed, kind, name), folder/f"{split}-lock.json")
                    row = score(d, cfg["simulation"]["task"], cfg["simulation"]["disturbance"],
                              cfg["experiment"]["force_n"])
                    if (row["fit"], row["seed"], row["kind"], row["method"]) != (fit, seed, kind, name):
                        raise ValueError("Trace identity changed")
                    k = row["k"]
                    key = (k, *d["goal"], *d["block"][0], *d["grip"][0])
                    if signature is not None and key != signature:
                        raise ValueError("Unmatched initial states")
                    signature = key
                    if kind == "clean":
                        prefix = d["block"][:k+1]
                        axis = d["goal"] - prefix[0,:2]
                        if np.any(d["force"]):
                            raise ValueError("Unexpected clean intervention")
                    else:
                        np.testing.assert_allclose(prefix, d["block"][:k+1], rtol=0, atol=1e-8)
                        force = d["force"]
                        if not np.isclose(np.linalg.norm(force), cfg["experiment"]["force_n"]) or not np.isclose(force @ axis, 0.):
                            raise ValueError("Incorrect lateral force")
                        if fit == cfg["fits"][0] and name == NAMES[0]:
                            reference = force
                        np.testing.assert_array_equal(force, reference)
                    rows.append(row)
    result = dict(episodes=len(rows), conditions={}, differences={})
    for kind in ("clean", "pulse"):
        data = {n: [r for r in rows if r["kind"] == kind and r["method"] == n] for n in NAMES}
        result["conditions"][kind] = {n: summary(g) for n, g in data.items()}
        result["differences"][kind] = {}
        for mode in (*MODES, "Dense-vs-continued"):
            new, old = ((data["Recovery-Dense"], data["Continued-Dense"])
                        if mode == "Dense-vs-continued" else (data["Recovery-"+mode], data["Base-"+mode]))
            stats = {"final": paired(new, old, "success")}
            if split == "test":
                previous = {(r["seed"], r["fit"]): r["success"] for r in old}
                stats["gains"] = sum(r["success"] and not previous[r["seed"], r["fit"]] for r in new)
                stats["losses"] = sum(not r["success"] and previous[r["seed"], r["fit"]] for r in new)
            if kind == "pulse":
                stats["recovery"] = paired(new, old, "recovery_ms")
            result["differences"][kind][mode] = stats
            print(kind, mode, "comparator / recovery final holds", sum(r["success"] for r in old),
                  sum(r["success"] for r in new), "of", len(old))
    with (folder / f"{split}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(folder / f"{split}.json", result)


def run(root, device, split, workers):
    folder = root / f"policies-{device}"
    cfg = read(root / "manifest.json")
    inputs = dict(manifest=fingerprint(root / "manifest.json"),
                  training=fingerprint(folder / "training.json"),
                  continued=fingerprint(folder / "continued/training.json"))
    if source_config(root) != cfg or any(read(d / "training.json")["manifest_sha256"] != inputs["manifest"]
                                        for d in (folder, folder / "continued")):
        raise ValueError("Inputs differ from collection or training")
    if split == "test":
        freeze_inputs(folder/"pilot-lock.json", inputs, create=False)
        inputs["pilot"] = fingerprint(folder / "pilot.json")
    lock = folder / f"{split}-lock.json"
    freeze_inputs(lock, inputs, create=not any((folder/split).glob("*.npz")))
    (folder / split).mkdir(exist_ok=True)
    seeds = starts(cfg["experiment"], split)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        list(pool.map(trials, [(folder, cfg, split, seeds[i::workers]) for i in range(workers)]))
    analyze(folder, cfg, split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--split", choices=["pilot", "test"], required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.run, args.device, args.split, args.workers)
