"""Goal-aligned action coordinates for the same two-hidden-layer chunk policy."""
import torch
from torch import nn

from .policy import features


def frame(q, goal):
    delta = goal - q[..., :2]
    length = delta.norm(dim=-1, keepdim=True)
    along = delta / length.clamp_min(1e-7)
    normal = torch.stack((-along[..., 1], along[..., 0]), -1)
    return torch.stack((along, normal), -2), length


def rotate(x, basis):
    return (basis * x.unsqueeze(-2)).sum(-1)


def relative(v, basis):
    return torch.cat((rotate(v[..., :2], basis), rotate(v[..., 2:4], basis), v[..., 4:]), -1)


def encode(q, prev, past, goal, variant):
    if variant == "world":
        return features(q, prev, goal), None
    basis, distance = frame(q, goal)
    offset = rotate(q[..., 2:4] - q[..., :2], basis)
    behind = torch.cat((offset[..., :1] + .07, offset[..., 1:]), -1)
    fields = [distance, offset, q[..., 4:5], behind.norm(dim=-1, keepdim=True),
              offset[..., 1:].abs(), offset.norm(dim=-1, keepdim=True), relative(q-prev, basis)]
    if variant == "history":
        fields.append(relative(prev-past, basis))
    return torch.cat(fields, -1), basis


def project(plan, basis, inverse=False):
    if basis is None:
        return plan
    transform = basis if inverse else basis.transpose(-2, -1)
    return torch.cat((plan[..., :2] @ transform, plan[..., 2:]), -1)


class Chunk(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in ("world", "aligned", "history"):
            raise ValueError(variant)
        self.variant = variant
        width = 17 if variant == "history" else 12
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.net = nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Linear(128, 128),
                                 nn.ReLU(), nn.Linear(128, 24), nn.Tanh())

    def forward(self, x):
        return self.net((x-self.center)/self.scale).reshape(-1, 8, 3)

    def plan(self, q, prev, past, goal):
        x, basis = encode(q, prev, past, goal, self.variant)
        return project(self(x[None])[0], basis, inverse=True).clamp(-1, 1)


def load_chunk(path):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if path.name != f"{ck['variant']}-{ck['seed']}.pt" or path.parent.name != f"r{ck['iteration']}":
        raise ValueError("Checkpoint metadata differs from path")
    model = Chunk(ck["variant"])
    model.load_state_dict(ck["model"])
    return model.eval().requires_grad_(False)
