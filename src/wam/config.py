from pathlib import Path
import tomllib


def load(path="configs/fetch.toml"):
    with Path(path).open("rb") as stream:
        cfg = tomllib.load(stream)
    t, d = cfg["task"], cfg["disturbance"]
    if not (1 <= t["hold"] <= t["horizon"]
            and 0 < t["min_distance"] < t["max_distance"]
            and 0 < t["tolerance"] < t["min_distance"]
            and t["camera_distance"] > 0):
        raise ValueError("Invalid task geometry or horizon")
    if not (1 <= d["first"] <= d["last"] <= t["horizon"] - d["duration"]
            and 0 < d["duration"] and 0 < d["mask"] <= 64
            and 0 < d["shift"] <= 0.04):
        raise ValueError("Invalid intervention schedule or size")
    return cfg
