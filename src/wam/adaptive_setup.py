"""Frozen model loading and disjoint experimental partitions."""
import json
from pathlib import Path
import tomllib

import torch

from .adaptive import Adaptive, VARIANTS
from .config import load
from .dynamics import ForwardModel
from .evaluate_policy import controllers
from .policy import fingerprint, frozen_encoder


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def starts(cfg, split):
    section = cfg[split]
    return range(section["start"], section["start"] + section["count"])


def check_splits(cfg):
    # Demonstration, encoder, policy and dynamics experiments use resets below 6100.
    seen = set(range(6100)) | {cfg["warmup"]}
    for key in ("calibration", "validation", "test"):
        ids = starts(cfg, key)
        if not ids or ids.start < 0 or seen.intersection(ids):
            raise ValueError(f"Empty or overlapping {key} split")
        seen.update(ids)


def configuration(profile):
    cfg = tomllib.loads(Path("configs/adaptive.toml").read_text())
    check_splits(cfg)
    cfg.update(simulation=load(), profile=profile, fits=cfg[profile]["seeds"])
    pol, dyn = Path(cfg["policies"]), Path(cfg["dynamics"])
    pc, dc = read(pol / "run.json"), read(dyn / "run.json")
    files = [pc["encoder"], pol / "run.json", dyn / "run.json", dc["policy"]]
    files += [pol / f"s{s}-h{h}/best.pt" for s in cfg["fits"] for h in (1, 8)]
    files += [dyn / f"model-{s}/best.pt" for s in dc["seeds"]]
    cfg["hashes"] = {str(f): fingerprint(f) for f in files}
    if (cfg["simulation"] != pc["simulation"] or cfg["simulation"] != dc["simulation"]
            or fingerprint(dc["policy"]) != dc["policy_sha256"]
            or not fingerprint(pc["encoder"]) == pc["encoder_sha256"] == dc["encoder_sha256"]):
        raise ValueError("Incompatible simulator configuration or checkpoints")
    return cfg


def load_models(cfg, device):
    if any(fingerprint(f) != digest for f, digest in cfg["hashes"].items()):
        raise ValueError("Frozen experiment inputs changed")
    pol, dyn = Path(cfg["policies"]), Path(cfg["dynamics"])
    pc, dc = read(pol / "run.json"), read(dyn / "run.json")
    encoder = frozen_encoder(pc["encoder"], device)
    models = []
    for seed in dc["seeds"]:
        ck = torch.load(dyn / f"model-{seed}/best.pt", map_location="cpu", weights_only=True)
        if ck["seed"] != seed or ck["encoder_sha256"] != pc["encoder_sha256"]:
            raise ValueError("Incompatible forward model")
        model = ForwardModel()
        model.load_state_dict(ck["model"])
        models.append(model.to(device).eval().requires_grad_(False))
    return {s: controllers(pol, pc, device, encoder, s) for s in cfg["fits"]}, models


def monitor(base, models, limits=None, threshold=None, enabled=0):
    chunk = base["Chunk-8"]
    return Adaptive(chunk.encoder, chunk.policy, models, limits,
                    float("inf") if threshold is None else threshold, enabled)


def methods(bases, models, decision):
    for fit, base in bases.items():
        for name, enabled in VARIANTS.items():
            base[name] = monitor(base, models, decision["limits_mm"][str(fit)],
                                 decision["threshold"], enabled)
    return bases
