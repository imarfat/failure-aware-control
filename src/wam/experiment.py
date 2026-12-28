"""Immutable experiment inputs and per-record integrity for resumable runs."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile

import numpy as np

from .policy import fingerprint


def environment():
    files = sorted(Path(__file__).parent.glob("*.py"))
    source = "".join(f"{p.name} {fingerprint(p)}\n" for p in files)
    return dict(python=platform.python_version(), source=hashlib.sha256(source.encode()).hexdigest(),
                packages={p: version(p) for p in ("torch", "numpy", "gymnasium",
                                                  "gymnasium-robotics", "mujoco")})


def freeze_inputs(path, inputs, *, create=True):
    """Only a recording stage may create a lock. Never replace a prior decision."""
    entry = dict(inputs, environment=environment())
    if not path.exists() and create:
        with path.open("x") as stream:
            json.dump(entry, stream, indent=2, allow_nan=False)
            stream.write("\n")
    if not path.is_file() or json.loads(path.read_text()) != entry:
        raise ValueError(f"Missing or incompatible lock {path}. Use a fresh run directory.")
    return entry


def _digest(path, lock, data):
    # Include the filename to catch accidental copies between trials.
    digest = hashlib.sha256((fingerprint(lock) + path.name).encode())
    for key in sorted(data):
        a = np.asarray(data[key])
        digest.update(repr((key, a.dtype.str, a.shape)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def save_record(path, lock, **data):
    checksum = _digest(path, lock, data)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        np.savez_compressed(tmp, **data, checksum=checksum)
        tmp.flush()
        # Link only a complete file and fail if another worker already wrote it.
        path.hardlink_to(tmp.name)


def read_record(path, lock):
    with np.load(path, allow_pickle=False) as record:
        data = dict(record)
    if "checksum" not in data or data.pop("checksum").item() != _digest(path, lock, data):
        raise ValueError(f"Unverified or changed cached record {path}")
    return data
