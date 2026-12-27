"""Serial batch-one deployment timing on identical recorded observations per device."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .adaptive_metrics import NAMES, cost
from .adaptive_setup import read, starts, write
from .adaptive_trials import filename, reference_controls
from .policy import fingerprint
from .policy_rollout import CONDITIONS
from .train_policy import runtime


def replay(ctl, data):
    ctl.reset()
    cuda = ctl.device.type == "cuda"
    timings = []
    goal = data["goal"]
    for t, (rgb, grip) in enumerate(zip(data["rgb"][:-1], data["grip"][:-1])):
        if cuda:
            torch.cuda.synchronize()
        tic = perf_counter_ns()
        ctl.act(t, rgb, grip, goal)
        if cuda:
            torch.cuda.synchronize()
        timings.append((perf_counter_ns() - tic) / 1e6)
    return timings, ctl.calls


def bench(root, cfg, decision, cases, device, names=NAMES, builder=reference_controls):
    info = runtime(device == "cpu")
    controls = builder(cfg, decision, device)
    results, raw = {}, {}
    for kind, seeds in cases.items():
        times = {n: [] for n in names}
        calls = {n: [] for n in names}
        for fit, group in controls.items():
            for seed in seeds:
                offset = (seed + fit) % len(names)
                for name in names[offset:] + names[:offset]:
                    with np.load(root / "test" / filename(fit, seed, kind, name)) as d:
                        data = {k: d[k] for k in ("rgb", "grip", "goal")}
                    if seed == seeds[0]:
                        replay(group[name], data)
                    ticks, count = replay(group[name], data)
                    times[name].append(ticks)
                    calls[name].append(count)
        results[kind] = {}
        for name in names:
            ticks = np.asarray(times[name])
            raw[kind + "_" + name] = ticks
            stats = cost(ticks, decision["budget_ms"])
            # Open-loop timing replays do not determine closed-loop budget feasibility.
            del stats["within_budget"]
            results[kind][name] = stats | dict(episodes=len(ticks), calls=float(np.mean(calls[name])))
        print(device, kind, "adaptive mean episode ms", results[kind]["Adaptive"]["inference_ms"], flush=True)
    return dict(runtime=info, conditions=results), raw


def measure(root, paired, count):
    cfg = read(root / "manifest.json")
    decision = read(root / "decision.json")
    lock = read(root / "test.json")
    for key in ("manifest", "decision"):
        if fingerprint(root / f"{key}.json") != lock[key]:
            raise ValueError("Frozen experiment settings changed")
    excluded = set(read(root / "results.json")["excluded_shift_seeds"])
    cases = {kind: [seed for seed in starts(cfg, "test")
                    if kind != "shift" or seed not in excluded][:count] for kind in CONDITIONS}
    if count < 1 or not all(cases.values()):
        raise ValueError("Missing valid timing cases")
    deployment = cfg["runtime"]["device"]
    if paired:
        runtime(False)  # Verify CUDA before beginning the paired measurement.
    devices = ["cpu", "cuda"] if paired else [deployment]
    report = dict(cases=cases, source_device=deployment, threshold=decision["threshold"],
                  budget_ms=decision["budget_ms"], devices={})
    stem = "paired-latency" if paired else "latency"
    for device in devices:
        summary, ticks = bench(root, cfg, decision, cases, device)
        report["devices"][device] = summary
        np.savez_compressed(root / f"{stem}-{device}.npz", **ticks)
    if paired:
        report["cuda_over_cpu"] = {
            k: {n: report["devices"]["cuda"]["conditions"][k][n]["inference_ms"] /
                   report["devices"]["cpu"]["conditions"][k][n]["inference_ms"] for n in NAMES}
            for k in CONDITIONS}
        print("Adaptive | mean episode ms | p95 tick ms | CUDA / CPU")
        for kind in CONDITIONS:
            cpu, gpu = (report["devices"][d]["conditions"][kind]["Adaptive"] for d in devices)
            print(f"{kind:10} {cpu['inference_ms']:6.2f} {gpu['inference_ms']:6.2f}  "
                  f"{cpu['p95_ms']:5.2f} {gpu['p95_ms']:5.2f}  "
                  f"{report['cuda_over_cpu'][kind]['Adaptive']:.2f}x")
    write(root / f"{stem}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--count", type=int, default=12)
    opts = parser.parse_args()
    measure(opts.run, opts.paired, opts.count)
