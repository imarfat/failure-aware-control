"""Freeze validation inputs and compare policies on a fresh matched partition."""
import argparse
from pathlib import Path

from .adaptive_setup import write
from .policy import fingerprint
from .robust_diagnosis import expert_trial, settings
from .recovery_data import Push
from .experiment import freeze_inputs
from .robust_trials import checkpoint, sibling, validate, verify_trials


def test_specs(seeds):
    return [[name, 3, variant, mode, seeds] for name, variant, mode in [
        ("parent", "parent", "1"), ("expertfit", "expertfit", "1"),
        ("continuous", "aligned", "1"), ("history", "history", "1"),
        ("eight", "aligned", "8"), ("four", "aligned", "4"),
        ("two", "aligned", "2"), ("dense", "aligned", "dense"), ("burst", "aligned", "burst")]]


def freeze(root, *, create=False):
    spec, cfg = settings()
    source = Path(spec["source"])
    control = sibling(root, "expert")
    paths = []
    for folder, tags in ((root, ("v1", "v2", "v3", "memory", "cadence", "adaptive")),
                         (control, ("v3",))):
        for tag in tags:
            verify_trials(folder, tag, spec, cfg, "validation")
            paths.extend([folder/tag/"scores.json", folder/tag/"settings.json"])
    paths += [root / "pilot-latency.json", root / "history-errors.json", root / "diagnosis.json",
              root / "expert.json", source / "manifest.json"]
    for s in spec["seeds"]:
        paths += [root / f"r3/{v}-{s}.pt" for v in ("aligned", "history")]
        paths += [checkpoint(root, 3, "expertfit", s), source / f"policies-cpu/s{s}-h8/best.pt"]
    entry = dict(spec=spec, specs=test_specs(spec["seeds"]), hashes={str(p): fingerprint(p) for p in paths},
                 frozen=cfg["hashes"], rule=cfg["rule"])
    lock = root / "test-lock.json"
    return freeze_inputs(lock, entry, create=create and not (root/"test").exists())


def run(root, workers):
    decision = freeze(root, create=True)
    validate(root, "test", decision["specs"], workers, split="test")
    spec, cfg = settings()
    start, count = spec["test"]["start"], spec["test"]["count"]
    reference = {}
    with Push(cfg["simulation"], render=False) as env:
        for kind, force in (("clean", 0.), ("pulse", 50.)):
            failed = [s for s in range(start, start+count) if not expert_trial(env, s, force)]
            reference[kind] = dict(n=count, holds=count-len(failed), failed=failed)
    write(root / "test-expert.json", reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.root, args.workers)
