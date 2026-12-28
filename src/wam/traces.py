"""Common final-hold definition and validation of archived control episodes."""
import numpy as np

from .disturbances import Event

SPARSE_AGES = (1, 3)


def held(blocks, goal, task):
    b = np.asarray(blocks)
    dist = np.linalg.norm(b[-task["hold"]:, :2] - goal, axis=1)
    return bool(len(dist) == task["hold"] and np.all(dist <= task["tolerance"]) and
                np.all(abs(b[:, :2] - [1.30, .75]) <= [.25, .35]) and np.all(b[:, 2] > .39))


def validate_trace(record, sim, *, force_n=None, expected=None, mode=None):
    """Check a complete rollout, including redundant scores, before reuse or analysis."""
    task, dist = sim["task"], sim["disturbance"]
    n = task["horizon"]
    shapes = dict(block=(n+1, 3), grip=(n+1, 3), goal=(2,), applied=(n, 3),
                  distance=(n+1,), timing=(n, 4), delta=(2,), rgb=(n+1, 64, 64, 3))
    scalars = dict(fit="iu", seed="iu", k="iu", method="U", kind="U", valid="b",
                   contact="b", success="b", final_mm="f", calls="iu", encodes="iu", discarded="iu")
    if force_n is not None:
        shapes["force"] = (2,)
        scalars["lateral_mm"] = "f"
    missing = (shapes.keys() | scalars.keys()) - record.keys()
    if missing:
        raise ValueError(f"Missing trace fields {sorted(missing)}")
    d = {key: record[key] for key in shapes.keys() | scalars.keys()}
    for key, shape in shapes.items():
        a = d[key]
        if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError(f"Invalid trace array {key}")
    for key, types in scalars.items():
        a = d[key]
        if a.shape or a.dtype.kind not in types or (types == "f" and not np.isfinite(a)):
            raise ValueError(f"Invalid trace scalar {key}")
        d[key] = a.item()
    fit, seed, kind, name = (d[key] for key in ("fit", "seed", "kind", "method"))
    if expected is not None and (fit, seed, kind, name) != expected:
        raise ValueError("Trace identity mismatch")
    allowed = ("clean", "pulse") if force_n is not None else ("clean", "shift", "loss", "occlusion")
    if kind not in allowed or (not d["valid"] and kind != "shift"):
        raise ValueError("Invalid trial condition")
    if (d["rgb"].dtype != np.uint8 or np.any(abs(d["applied"]) > 1)
            or np.any(d["timing"] < 0) or not 1 <= d["calls"] <= d["encodes"] <= n
            or not 0 <= d["discarded"] <= 7*(d["calls"]-1)):
        raise ValueError("Invalid images, commands, timing or counters")
    b, g, k = d["block"], d["goal"], d["k"]
    delta = g - b[0, :2]
    length = np.linalg.norm(delta)
    if not task["min_distance"] <= length <= task["max_distance"]:
        raise ValueError("Invalid reset distance")
    event = Event.sample(dist, "shift" if kind == "pulse" else kind, seed, delta/length)
    if k != event.k or not np.allclose(d["delta"], 0 if kind == "pulse" else event.delta, rtol=0, atol=1e-9):
        raise ValueError("Incorrect event schedule")
    if kind == "loss" and np.any(d["applied"][k:k+event.duration]):
        raise ValueError("Missing command suppression")
    if force_n is not None:
        if k+4 > n:
            raise ValueError("Missing lateral measurement observation")
        axis = event.delta / dist["shift"]
        lateral = 1000 * (b[k+4, :2] - b[k, :2]) @ axis
        if (not np.allclose(d["force"], force_n*axis, atol=1e-8, rtol=0)
                or abs(lateral-d["lateral_mm"]) > 1e-6):
            raise ValueError("Incorrect force or lateral displacement")
    distance = np.linalg.norm(b[:, :2]-g, axis=1)
    if (not np.allclose(distance, d["distance"], atol=1e-9, rtol=0)
            or abs(distance[-1]*1000-d["final_mm"]) > 1e-6
            or d["success"] != (d["valid"] and held(b, g, task))):
        raise ValueError("Inconsistent distances or final hold")
    _validate_plans(record, d, n, mode, force_n is not None)


def _validate_plans(record, d, n, mode, physical):
    name = d["method"]
    if mode is None:
        mode = {"sparse": "sparse", "burst": "burst", "dense": "dense", "two": "2", "four": "4", "eight": "8",
                "continuous": "1", "history": "1", "expertfit": "1", "parent": "1"}.get(name)
    if physical and mode is None:
        mode = {"Dense": "dense", "Every-4": "4", "Continuous": "1"}.get(name.partition("-")[2])
        if mode is None:
            raise ValueError("Unknown pulse controller")
    if mode is None and (name == "BC" or name.startswith("Chunk-")):
        mode = "1" if name == "BC" else name.split("-")[1]
    if "age" not in record and "alarm" not in record:
        if mode not in ("1", "2", "4", "8"):
            raise ValueError("Missing controller telemetry")
        interval = int(mode)
        calls = len(range(0, n, interval))
        encodes = sum(t % interval in (0, interval-1) for t in range(n))
        discarded = 0 if name == "BC" else (calls-1)*(8-interval)
        if (d["calls"], d["encodes"], d["discarded"]) != (calls, encodes, discarded):
            raise ValueError("Incorrect fixed schedule")
        return
    if not {"age", "alarm"} <= record.keys():
        raise ValueError("Incomplete controller telemetry")
    age, alarm = record["age"], record["alarm"]
    if (age.shape != (n,) or age.dtype.kind not in "iu" or alarm.shape != (n,)
            or alarm.dtype.kind not in "biu" or np.any(alarm < 0)
            or np.any(alarm > (1 if physical else 7))):
        raise ValueError("Invalid controller telemetry")
    burst = mode in ("burst", "sparse")
    interval = 4 if burst else 8 if mode in (None, "dense") else int(mode)
    eligible = {"sparse": SPARSE_AGES, "burst": (1, 2, 3),
                "dense": range(2, 8), None: range(2, 8)}.get(mode, ())
    encoded = set()
    last = until = calls = discarded = 0
    for t, (a, fired) in enumerate(zip(age, alarm)):
        renewal = t <= until or t-last == interval
        if a != t-last or (fired and (renewal or a not in eligible)):
            raise ValueError("Invalid age or alarm")
        if mode == "sparse":
            if renewal or a in SPARSE_AGES:
                encoded.add(t)
            if (renewal or fired) and t:
                encoded.add(t-1)
        if fired and burst:
            until = t+8
        if renewal or fired:
            calls += 1
            if t:
                discarded += 8-int(a)
            last = t
    if (calls, discarded) != (d["calls"], d["discarded"]):
        raise ValueError("Plan count or discarded commands disagree with telemetry")
    if physical:
        encodes = n if mode in ("dense", "burst", "1") else 2*calls-1
        if mode == "sparse":
            encodes = len(encoded)
        if d["encodes"] != encodes:
            raise ValueError("Incorrect encoding count")
    else:
        if "dropped" not in record or not np.array_equal(record["dropped"], np.where(alarm, 8-age, 0)):
            raise ValueError("Inconsistent dropped commands")
