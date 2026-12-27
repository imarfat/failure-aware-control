"""Action-conditioned displacement models. Positions and increments are in metres."""
import torch
from torch import nn

H = 8


def inputs(q, delta, action):
    # Retain block xy and gripper height, express gripper xy relative to the block.
    return torch.cat((q[..., :2], q[..., 2:4] - q[..., :2], q[..., 4:5], delta, action), -1)


class ForwardModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(13, 64), nn.ReLU(), nn.Linear(64, 64),
                                 nn.ReLU(), nn.Linear(64, 5))
        self.register_buffer("center", torch.zeros(13))
        self.register_buffer("scale", torch.ones(13))
        self.register_buffer("delta_center", torch.zeros(5))
        self.register_buffer("delta_scale", torch.ones(5))

    @torch.no_grad()
    def normalize(self, z, action, successor):
        x = inputs(z[:, :5], z[:, 5:], action)
        d = successor - z[:, :5]
        self.center.copy_(x.mean(0))
        self.scale.copy_(x.std(0).clamp_min(.001))
        self.delta_center.copy_(d.mean(0))
        self.delta_scale.copy_(d.std(0).clamp_min(.001))

    def forward(self, z, actions):
        q, delta = z.split(5, dim=-1)
        path = []
        for action in actions.unbind(1):
            x = (inputs(q, delta, action) - self.center) / self.scale
            delta = self.net(x) * self.delta_scale + self.delta_center
            q = q + delta
            path.append(q)
        return torch.stack(path, 1)


def windows(q, commands, cut=None):
    """Build rollout windows excluding the transition into the edited frame at cut."""
    n = len(commands)
    if q.shape != (n + 1, 5) or commands.shape != (n, 3):
        raise ValueError("Expected n xyz commands and n+1 observations of dimension five")
    delta = torch.diff(q, dim=0, prepend=q[:1])
    start = torch.arange(n)[:, None]
    idx = start + torch.arange(H)
    valid = idx < n
    if cut is not None:
        if not 1 <= cut <= n:
            raise ValueError("Invalid state-edit index")
        valid &= (start >= cut) | (idx + 1 < cut)
        delta[cut] = 0  # the injected jump does not describe physical velocity
    keep = valid[:, 0]
    ids = idx[keep].clamp(max=n - 1)
    z = torch.cat((q[:-1], delta[:-1]), -1)
    return z[keep], commands[ids], q[ids + 1], valid[keep]


def rollout_loss(path, target, mask, scale):
    coordinate_mse = ((path - target) / scale).square().mean(-1)
    return ((coordinate_mse * mask).sum(1) / mask.sum(1)).mean()


def ensemble(models, z, commands):
    paths = torch.stack([model(z, commands) for model in models])
    mean = paths.mean(0)
    spread = ((paths[..., :2] - mean[..., :2]).square().sum(-1).sum(0)
              / (len(models) - 1)).sqrt()
    return mean, spread, paths
