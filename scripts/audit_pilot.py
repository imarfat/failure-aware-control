"""Verify matched runs, independently rescore episodes and export a summary."""
import argparse
import json
from pathlib import Path

import numpy as np


def audit(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    task = manifest["config"]["task"]
    dist = manifest["config"]["disturbance"]
    args = manifest["arguments"]
    seeds = range(args["start"], args["start"] + args["count"])
    kinds = ("clean", "shift", "loss", "occlusion")
    rows = {kind: [] for kind in kinds}
    effective = 0
    for seed in seeds:
        for kind in kinds:
            with np.load(directory / f"{seed:06d}-{kind}.npz") as episode:
                a = dict(episode)
            if a["seed"] != seed or a["kind"] != kind:
                raise ValueError("Unexpected trial identity")
            k = int(a["k"])
            if kind == "clean":
                reference = a
            if (k != reference["k"] or a["rgb"].shape != (task["horizon"] + 1, 64, 64, 3)
                    or a["rgb"].dtype != np.uint8):
                raise ValueError("Mismatched schedule or camera recording")
            np.testing.assert_array_equal(a["goal"], reference["goal"])
            np.testing.assert_array_equal(a["rgb"][:k], reference["rgb"][:k])
            if kind == "occlusion":
                np.testing.assert_array_equal(a["block"], reference["block"])
                changed = np.any(a["rgb"] != reference["rgb"], axis=(1, 2, 3))
                np.testing.assert_array_equal(np.flatnonzero(changed), np.arange(k, k + dist["duration"]))
            if kind == "shift":
                difference = a["block"][k, :2] - reference["block"][k, :2]
                np.testing.assert_allclose(np.linalg.norm(difference), dist["shift"])
            if kind == "loss":
                if a["applied"][k:k + dist["duration"]].any():
                    raise ValueError("Command loss missing")
                effective += int(np.any(a["applied"] != a["intended"]))
            error = np.linalg.norm(a["block"][:, :2] - a["goal"], axis=1)
            np.testing.assert_allclose(error, a["distance"])
            table = np.all(abs(a["block"][:, :2] - [1.30, .75]) <= [.25, .35])
            held = np.all(error[-task["hold"]:] <= task["tolerance"])
            passed = a["valid"] and table and np.min(a["block"][:, 2]) > .39 and held
            if passed != a["success"]:
                raise ValueError("Incorrect recorded success")
            rows[kind].append((bool(passed), bool(a["valid"]), error[-1] * 1000))
    result = {}
    for kind, values in rows.items():
        passed, valid, errors = zip(*values)
        result[kind] = dict(success=sum(passed), valid=sum(valid), total=len(seeds),
                            median_final_mm=round(float(np.median(errors)), 2),
                            failed_seeds=[s for s, ok in zip(seeds, passed) if not ok])
    result["loss"]["changed_commands_in_episodes"] = effective
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(audit(parser.parse_args().directory), indent=2))
