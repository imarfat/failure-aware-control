"""Frozen visual features and supervised one- or eight-command policies."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .vision import BlockEncoder


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_encoder(path, device):
    encoder = BlockEncoder()
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    encoder.load_state_dict(checkpoint["model"])
    return encoder.to(device).eval().requires_grad_(False)


def features(q, previous, goal):
    # Invertible coordinates of (q, q - previous, goal). Height is absolute.
    return torch.cat((goal - q[..., :2], q[..., 2:4] - q[..., :2],
                      q[..., 4:5], q - previous, goal), dim=-1)


class Policy(nn.Module):
    def __init__(self, horizon):
        super().__init__()
        if horizon not in (1, 8):
            raise ValueError("Expected 1 or 8 commands")
        self.horizon = horizon
        self.register_buffer("mean", torch.zeros(12))
        self.register_buffer("std", torch.ones(12))
        self.net = nn.Sequential(nn.Linear(12, 128), nn.ReLU(), nn.Linear(128, 128),
                                 nn.ReLU(), nn.Linear(128, 3 * horizon), nn.Tanh())

    def forward(self, x):
        return self.net((x - self.mean) / self.std).reshape(-1, self.horizon, 3)


def targets(commands, cut=None):
    """Truncate labels at the next external state edit and episode end."""
    n = len(commands)
    start = torch.arange(n)[:, None]
    ids = start + torch.arange(8)
    mask = ids < n
    if cut is not None:
        mask &= (start >= cut) | (ids < cut)
    return commands[ids.clamp(max=n - 1)], mask


def imitation(pred, actions, mask):
    h = pred.shape[1]
    absolute = (pred - actions[:, :h]).abs().mean(-1)
    valid = mask[:, :h]
    return ((absolute * valid).sum(1) / valid.sum(1)).mean()


@torch.no_grad()
def demonstrations(folder, encoder, device):
    """Encode each frame once and derive policy inputs without simulator block labels."""
    samples, seeds = [], set()
    for path in sorted(folder.rglob("*.npz")):
        with np.load(path, allow_pickle=False) as rec:
            kind = str(rec["kind"])
            if kind == "explore":
                continue
            if kind not in ("clean", "correction"):
                raise ValueError(f"Unexpected imitation source {path}")
            if not (rec["success"] and rec["valid"]):
                continue
            seeds.add(int(rec["seed"]))
            frames = torch.from_numpy(rec["rgb"][:-1]).permute(0, 3, 1, 2)
            xy = encoder(frames.to(device).float() / 255).cpu()
            q = torch.cat((xy, torch.from_numpy(rec["grip"][:-1]).float()), 1)
            goal = torch.from_numpy(rec["goal"]).float().expand(len(q), 2)
            x = features(q, torch.cat((q[:1], q[:-1])), goal)
            y, valid = targets(torch.from_numpy(rec["intended"]).float(),
                               int(rec["k"]) if kind == "correction" else None)
            samples.append((x, y, valid))
    if not samples or len(samples) != len(seeds):
        raise ValueError("Expected a nonempty split with unique demonstration seeds")
    return tuple(torch.cat(t).to(device) for t in zip(*samples)), seeds


class Controller:
    """Only RGB, proprioception and goal cross this interface."""
    def __init__(self, encoder, policy, interval):
        if not 1 <= interval <= policy.horizon:
            raise ValueError("Interval exceeds policy horizon")
        self.encoder, self.policy, self.interval = encoder, policy, interval
        self.device = policy.mean.device
        self.reset()

    @property
    def discarded(self):
        # Exclude the unused suffix at episode termination.
        return (self.policy.horizon - self.interval) * max(0, self.calls - 1)

    def reset(self):
        self.previous = self.queue = None
        self.calls = self.encodes = 0

    @torch.inference_mode()
    def act(self, t, rgb, grip, goal):
        # For a queued plan only the observation just before renewal is needed.
        age = t % self.interval
        if age == 0 or age == self.interval - 1:
            image = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)
            block = self.encoder(image.unsqueeze(0).float() / 255)[0]
            self.encodes += 1
            q = torch.cat((block, torch.as_tensor(grip, device=self.device, dtype=torch.float32)))
            if age == 0:
                target = torch.as_tensor(goal, dtype=torch.float32, device=self.device)
                x = features(q, q if self.previous is None else self.previous, target)
                self.queue = self.policy(x.unsqueeze(0))[0].cpu().numpy()
                self.calls += 1
            self.previous = q
        return self.queue[age]
