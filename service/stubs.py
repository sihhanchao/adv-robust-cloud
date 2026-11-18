"""Placeholders for the modules owned by A and B.

These let the service run end-to-end before the real code exists.
app.py prefers the real modules and only falls back to these:

    models/load.py                  -> load_model(name)             (A)
    attacks_defenses/defenses.py    -> DEFENSES                     (B)
    attacks_defenses/smoothing.py   -> smoothed_predict(...)        (B)

The stub model is a randomly initialised PreAct ResNet-18, so its
predictions are meaningless; only the plumbing and timing are real.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_NAMES = ("baseline", "gaussian", "fast_at", "robustbench")
NUM_CLASSES = 10

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2471, 0.2435, 0.2616)


class Normalize(nn.Module):
    """Normalisation as the first layer, so the model takes [0,1] inputs."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


class PreActBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.shortcut = None
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Conv2d(in_planes, planes, 1, stride, bias=False)

    def forward(self, x):
        out = F.relu(self.bn1(x))
        shortcut = self.shortcut(out) if self.shortcut is not None else x
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        return out + shortcut


class PreActResNet18(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.normalize = Normalize(CIFAR10_MEAN, CIFAR10_STD)
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        layers, in_planes = [], 64
        for planes, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
            layers += [PreActBlock(in_planes, planes, stride), PreActBlock(planes, planes, 1)]
            in_planes = planes
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(512)
        self.linear = nn.Linear(512, num_classes)

    def forward(self, x):
        out = self.layers(self.conv1(self.normalize(x)))
        out = F.adaptive_avg_pool2d(F.relu(self.bn(out)), 1).flatten(1)
        return self.linear(out)


def load_model(name: str) -> nn.Module:
    """Stub for A's load_model: random weights, one fixed seed per name."""
    if name not in MODEL_NAMES:
        raise KeyError(name)
    torch.manual_seed(MODEL_NAMES.index(name))
    return PreActResNet18().eval()


def _identity(x: torch.Tensor) -> torch.Tensor:
    return x


# Stub for B's DEFENSES registry: defend(x) -> x, [0,1] in and out.
DEFENSES = {"none": _identity}


@torch.no_grad()
def smoothed_predict(model: nn.Module, x: torch.Tensor, n: int, sigma: float = 0.25):
    """Stub for B's randomized smoothing prediction.

    Makes n noisy copies of x, runs them as ONE batch, and returns
    (winning class, per-class vote shares).
    """
    noisy = x.repeat(n, 1, 1, 1) + sigma * torch.randn(n, *x.shape[1:])
    votes = torch.bincount(model(noisy).argmax(dim=1), minlength=NUM_CLASSES)
    shares = votes.to(torch.float32) / n
    return int(shares.argmax()), shares.tolist()
