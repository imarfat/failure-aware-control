"""Supervised RGB localization of the block centre in the table plane."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset


class BlockEncoder(nn.Module):
    """Normalized NCHW RGB -> planar block position in world metres."""
    def __init__(self):
        super().__init__()
        layers = []
        for cin, cout in [(3, 16), (16, 32), (32, 32)]:
            layers.extend([nn.Conv2d(cin, cout, 3, 2, 1), nn.ReLU()])
        self.network = nn.Sequential(*layers, nn.Flatten(), nn.Linear(2048, 64),
                                     nn.ReLU(), nn.Linear(64, 2))
        self.register_buffer("origin", torch.tensor([1.30, .75]))

    def forward(self, rgb):
        return self.origin + .1 * self.network(rgb)


class Frames(Dataset):
    """Cache valid training frames as bytes. Privileged labels stay separate."""
    def __init__(self, directory):
        images, labels = [], []
        self.seeds = set()
        for path in sorted(directory.rglob("*.npz")):
            with np.load(path, allow_pickle=False) as data:
                if not data["valid"]:
                    continue
                if str(data["kind"]) not in ("clean", "correction", "explore"):
                    raise ValueError(f"Evaluation condition in training input: {path}")
                if "rgb" not in data:
                    raise ValueError(f"Missing RGB in {path}")
                self.seeds.add(int(data["seed"]))
                images.append(data["rgb"])
                labels.append(data["block"][:, :2])
        if not images:
            raise ValueError(f"No valid RGB episodes in {directory}")
        self.images = torch.from_numpy(np.concatenate(images))
        self.labels = torch.from_numpy(np.concatenate(labels)).float()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index].permute(2, 0, 1).float() / 255, self.labels[index]


def splits(train, validation):
    datasets = Frames(train), Frames(validation)
    if datasets[0].seeds & datasets[1].seeds:
        raise ValueError("Reset seed shared across training and validation")
    return datasets
