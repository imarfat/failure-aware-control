import numpy as np


class Expert:
    """Privileged geometric demonstrator. All distances in metres."""
    def __init__(self):
        self.phase = "lift"

    def __call__(self, grip, block, goal):
        delta = goal - block[:2]
        distance = np.linalg.norm(delta)
        if distance < .019:
            return np.zeros(3, dtype=np.float32)
        direction = delta / distance
        offset = grip[:2] - block[:2]
        along = offset @ direction
        lateral = np.linalg.norm(offset - along * direction)
        behind = block[:2] - .070 * direction
        if self.phase in ("push", "down") and (lateral > .023 or along > -.012):
            self.phase = "lift"
        if self.phase == "lift" and grip[2] > .505:
            self.phase = "align"
        if self.phase == "align" and np.linalg.norm(grip[:2] - behind) < .008:
            self.phase = "down"
        if self.phase == "down" and grip[2] < .434:
            self.phase = "push"
        targets = {
            "lift": [*grip[:2], .52],
            "align": [*behind, .52],
            "down": [*behind, .421],
            "push": [*(block[:2] + direction * min(along + .018, -.020)), .421],
        }
        return np.clip((targets[self.phase] - grip) / .05, -1, 1).astype(np.float32)
