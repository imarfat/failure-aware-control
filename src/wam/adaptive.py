"""Online plan monitoring using camera estimates, proprioception and goal only."""
from collections import deque
from math import hypot, inf
from typing import NamedTuple

import torch

from .dynamics import H, ensemble
from .policy import features

# Bit flags preserve simultaneous causes of a single interruption.
ERROR, SPREAD, STALL = 1, 2, 4
ALL = ERROR | SPREAD | STALL
VARIANTS = {"Adaptive": ALL, "No-error": ALL ^ ERROR,
            "No-spread": ALL ^ SPREAD, "No-stall": ALL ^ STALL, "Error-only": ERROR}


class Tick(NamedTuple):
    age: int
    error_mm: float
    spread_mm: float
    stalled: bool
    alarm: int
    discarded: int
    distance_mm: float


def stalled(history):
    """Four observations within the active plan, distances in millimetres."""
    return (len(history) == 4 and history[-1][0] > 30
            and all(near for _, near in history)
            and history[0][0] - history[-1][0] < 5)


def alarm(age, error, spread, stuck, limits, threshold, enabled):
    if not 2 <= age < H:
        return 0
    e, u = limits[age - 1]
    fired = (ERROR if error / e > threshold else 0) | (SPREAD if spread / u > threshold else 0)
    if age >= 3 and stuck:
        fired |= STALL
    return fired & enabled


class Adaptive:
    """Issue a new forecast only when a plan expires or is interrupted."""
    def __init__(self, encoder, policy, models, limits=None, threshold=inf, enabled=0):
        if policy.horizon != H or len(models) != 3:
            raise ValueError("An eight-command policy and three forward models are required")
        self.encoder, self.policy, self.models = encoder, policy, models
        self.device = policy.mean.device
        self.limits = limits if limits is not None else [(1., 1.)] * (H - 1)
        self.threshold, self.enabled = threshold, enabled
        self.reset()

    def reset(self):
        self.previous = self.start = None
        self.history = deque(maxlen=4)
        self.calls = self.encodes = self.discarded = 0
        self.ticks = []

    @torch.inference_mode()
    def act(self, t, rgb, grip, goal):
        image = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)
        block = self.encoder(image.unsqueeze(0).float() / 255)[0]
        self.encodes += 1
        q = torch.cat((block, torch.as_tensor(grip, device=self.device, dtype=torch.float32)))
        x, y = block.tolist()
        distance = 1000 * hypot(x - goal[0], y - goal[1])
        near = hypot(x - grip[0], y - grip[1]) <= .065 and abs(grip[2] - .421) <= .015
        observation = (distance, bool(near))
        self.history.append(observation)
        age = t - self.start if self.start is not None else 0
        error = spread = 0.
        if age:
            # Element zero predicts the observation after the first command.
            px, py, spread = self.forecast[age - 1]
            error = 1000 * hypot(x - px, y - py)
        stuck = stalled(self.history)
        reason = alarm(age, error, spread, stuck, self.limits, self.threshold, self.enabled)
        dropped = H - age if reason else 0
        self.ticks.append(Tick(age, error, spread, stuck, reason, dropped, distance))
        if self.start is None or age == H or reason:
            self.discarded += dropped
            self.calls += 1
            prev = q if self.previous is None else self.previous
            target = torch.as_tensor(goal, device=self.device, dtype=torch.float32)
            plan = self.policy(features(q, prev, target).unsqueeze(0))
            z = torch.cat((q, q - prev)).unsqueeze(0)
            mean, u, _ = ensemble(self.models, z, plan)
            self.forecast = torch.cat((mean[0, :, :2], u[0, :, None] * 1000), 1).tolist()
            self.queue = plan[0].cpu().numpy()
            self.start = t
            self.history.clear()
            self.history.append(observation)
        self.previous = q
        return self.queue[t - self.start]
