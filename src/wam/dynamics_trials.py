"""Generate paired physical outcomes for forecasts without feedback interventions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .disturbances import Event
from .dynamics import H
from .policy import Controller, Policy, fingerprint, frozen_encoder
from .simulator import Fetch
from .train_dynamics import encode
from .train_policy import runtime


def verify_files(cfg):
    for name in ("encoder", "policy"):
        if fingerprint(cfg[name]) != cfg[name + "_sha256"]:
            raise ValueError(f"{name} weights have changed")


def policy_controller(cfg, encoder, device):
    checkpoint = torch.load(cfg["policy"], map_location="cpu", weights_only=True)
    if checkpoint["encoder_sha256"] != cfg["encoder_sha256"] or checkpoint["horizon"] != H:
        raise ValueError("The chosen policy must be an eight-command policy for this encoder")
    policy = Policy(H)
    policy.load_state_dict(checkpoint["model"])
    return Controller(encoder, policy.to(device).eval().requires_grad_(False), H)


def clean_episode(env, ctl, seed, length):
    direction = env.reset(seed)
    ctl.reset()
    rgb, grip, block, commands, contact = [], [], [], [], []
    for t in range(length + 1):
        rgb.append(env.frame())
        grip.append(env.grip)
        block.append(env.block[:2])
        if t:
            contact.append(env.interval_contact or env.touching())
        if t < length:
            commands.append(ctl.act(t, rgb[-1], grip[-1], env.goal))
            env.step(commands[-1])
    q = encode(ctl.encoder, np.stack(rgb), np.stack(grip), ctl.device).numpy()
    return direction, q, np.stack(block), np.stack(commands), np.array(contact)


def branch(env, ctl, seed, start, event, actions, clean_block, clean_grip):
    # Replay the identical command prefix from reset, then change only the physics.
    env.reset(seed)
    images, grip, block, contact, applied = [], [], [], [], []
    for t in range(start + H):
        cmd = event.apply(t, actions[t])
        env.step(cmd)
        if t + 1 == event.k:
            np.testing.assert_allclose(env.block[:2], clean_block[t + 1], atol=1e-6, rtol=0)
            np.testing.assert_allclose(env.grip, clean_grip[t + 1], atol=1e-6, rtol=0)
            if event.kind == "shift" and not env.shift(event.delta):
                return None
        if t >= start:
            applied.append(cmd)
            images.append(env.frame())
            grip.append(env.grip)
            block.append(env.block[:2])
            contact.append(env.interval_contact or env.touching())
    q = encode(ctl.encoder, np.stack(images), np.stack(grip), ctl.device).numpy()
    return dict(observed=q, physical=np.stack(block), applied=np.stack(applied),
                contact=np.array(contact))


def trials(cfg, device):
    verify_files(cfg)
    sim = cfg["simulation"]
    e = cfg["evaluation"]
    k = e["intervention"]
    start = (k - 1) // H * H
    length = sim["task"]["horizon"] // H * H
    if not (start < k and k + sim["disturbance"]["duration"] <= start + H <= length):
        raise ValueError("The intervention and command suppression must fit in one plan")
    ctl = policy_controller(cfg, frozen_encoder(cfg["encoder"], device), device)
    cases, invalid = [], []
    with Fetch(sim["task"]) as env:
        for i in range(e["count"]):
            seed = e["start"] + i
            direction, q, b, a, contact = clean_episode(env, ctl, seed, length)
            for s in range(0, length, H):
                z = np.r_[q[s], q[s] - q[max(0, s - 1)]]
                common = dict(seed=seed, start=s, state=z, intended=a[s:s + H],
                              origin=b[s], previous=q[max(0, s - 1)])
                future = slice(s + 1, s + H + 1)
                cases.append(dict(**common, kind="clean", observed=q[future], physical=b[future],
                                  applied=a[s:s + H], contact=contact[s:s + H]))
                if s != start:
                    continue
                schedule = dict(sim["disturbance"], first=k, last=k)
                for kind in ("shift", "loss"):
                    event = Event.sample(schedule, kind, seed, direction)
                    result = branch(env, ctl, seed, s, event, a, b, q[:, 2:])
                    if result is None:
                        invalid.append(seed)
                    else:
                        cases.append(dict(**common, kind=kind, **result))
            if (i + 1) % 10 == 0:
                print(f"Recorded {i + 1}/{e['count']} starts", flush=True)
    return {key: np.stack([case[key] for case in cases]) for key in cases[0]}, invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cpu-reference", action="store_true")
    args = parser.parse_args()
    if any((args.run/name).exists() for name in ("trials.npz", "invalid_shifts.json")):
        parser.error("Archived trials exist. Use a fresh run directory.")
    cfg = json.loads((args.run / "run.json").read_text())
    device = runtime(args.cpu_reference)["device"]
    if device != cfg["runtime"]["device"]:
        raise ValueError("Select the same device profile as training")
    data, invalid = trials(cfg, device)
    np.savez_compressed(args.run / "trials.npz", **data)
    (args.run / "invalid_shifts.json").write_text(json.dumps(invalid))


if __name__ == "__main__":
    main()
