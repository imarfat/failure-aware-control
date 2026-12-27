"""Residual-triggered control with configurable forecasting and observation cadence."""
from math import hypot

import torch

from .adaptive import ERROR, H, Tick
from .policy import features


class Residual:
    """Check selected plan ages and reconstruct consecutive inputs on renewal."""
    def __init__(self, encoder, policy, models, ages, limits=None, threshold=float("inf")):
        self.ages = frozenset(ages)
        if policy.horizon != H or len(models) not in (1, 3):
            raise ValueError("Expected an eight-step policy and one or three forward models")
        if not self.ages or not self.ages <= set(range(2, H)):
            raise ValueError("Interruption checks must fall between ages 2 and 7")
        self.encoder, self.policy, self.models = encoder, policy, models
        self.device = policy.mean.device
        self.limits = limits if limits is not None else [1.] * (H - 1)
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.previous = self.pending = self.start = None
        self.calls = self.encodes = self.discarded = 0
        self.ticks = []

    def observe(self, rgb, grip):
        image = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)
        block = self.encoder(image.unsqueeze(0).float() / 255)[0]
        self.encodes += 1
        return torch.cat((block, torch.as_tensor(grip, device=self.device, dtype=torch.float32)))

    @torch.inference_mode()
    def act(self, t, rgb, grip, goal):
        age = t - self.start if self.start is not None else 0
        # The dense control encodes every frame, including the first ineligible age.
        dense = len(self.ages) == H - 2
        if not dense and age not in self.ages and age not in (0, H):
            self.pending = (rgb.copy(), grip.copy())
            self.ticks.append(Tick(age, None, None, False, 0, 0, None))
            return self.queue[age]

        q = self.observe(rgb, grip)
        error, reason = None, 0
        if 0 < age < H:
            x, y = q[:2].tolist()
            px, py = self.forecast[age - 1]
            error = 1000 * hypot(x - px, y - py)
            if age in self.ages and error / self.limits[age - 1] > self.threshold:
                reason = ERROR
        dropped = H - age if reason else 0
        self.ticks.append(Tick(age, error, None, False, reason, dropped, None))
        if age in (0, H) or reason:
            # Both networks were trained with a one-tick difference. A skipped
            # image is encoded only when it immediately precedes a new plan.
            if self.pending is not None:
                self.previous = self.observe(*self.pending)
            prev = q if self.previous is None else self.previous
            target = torch.as_tensor(goal, dtype=torch.float32, device=self.device)
            plan = self.policy(features(q, prev, target).unsqueeze(0))
            z = torch.cat((q, q - prev)).unsqueeze(0)
            path = self.models[0](z, plan) if len(self.models) == 1 else torch.stack(
                [model(z, plan) for model in self.models]).mean(0)
            self.forecast = path[0, :, :2].tolist()
            self.queue = plan[0].cpu().numpy()
            self.start = t
            self.calls += 1
            self.discarded += dropped
        self.pending = None
        self.previous = q
        return self.queue[t - self.start]
