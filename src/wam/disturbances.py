"""Observations are indexed 0..T. Command t produces observation t+1."""
from dataclasses import dataclass

import numpy as np

CONDITIONS = ("clean", "shift", "loss", "occlusion", "correction", "explore")


@dataclass(frozen=True)
class Event:
    kind: str
    k: int
    duration: int
    delta: np.ndarray
    noise: np.ndarray

    @classmethod
    def sample(cls, cfg, kind, seed, direction):
        if kind not in CONDITIONS:
            raise ValueError(kind)
        rng = np.random.default_rng([seed, 918])
        k = int(rng.integers(cfg["first"], cfg["last"] + 1))
        side = rng.choice([-1, 1]) * np.array([-direction[1], direction[0]])
        size = {"shift": cfg["shift"], "correction": rng.uniform(.015, .030)}.get(kind, 0)
        n = cfg["duration"]
        return cls(kind, k, n, size * side, rng.uniform(-.45, .45, (n, 3)))

    def apply(self, t, action):
        applied = action.copy()
        if self.k <= t < self.k + self.duration:
            if self.kind == "loss":
                applied[:] = 0
            elif self.kind == "explore":
                applied = np.clip(action + self.noise[t - self.k], -1, 1)
        return applied.astype(np.float32)

    def obscure(self, t, image, centre, width):
        if self.kind == "occlusion" and self.k <= t < self.k + self.duration:
            x, y = np.clip(np.rint(centre).astype(int) - width // 2, 0, 64 - width)
            image[y:y + width, x:x + width] = 0
