"""get_model(name): uses A's models.load.load_model when it exists, otherwise public stand-in weights.

Stand-ins only let Part B develop before A delivers; numbers from them do not go into the report.
Set PARTB_USE_STUB=1 to force the stand-ins even when models/load.py exists.
"""
import os
import warnings

import torch.nn as nn

# name -> RobustBench CIFAR-10 L-inf model used as a stand-in
STUBS = {
    "baseline": "Standard",                 # undefended WRN-28-10
    "robustbench": "Sehwag2021Proxy_R18",   # ResNet-18 L-inf robust model (check name in the RobustBench list)
    "fast_at": "Wong2020Fast",              # PreAct ResNet-18, fast adversarial training
    "gaussian": "Standard",                 # no real stand-in: smoothing numbers will be meaningless
}


class TinyNet(nn.Module):
    """Small random CNN for smoke tests only."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(8 * 16, num_classes))

    def forward(self, x):
        return self.net(x)


def _stub(name):
    if name not in STUBS:
        raise KeyError(f"no stand-in for model '{name}'")
    if name == "gaussian":
        warnings.warn("Using an undefended stand-in for 'gaussian'; smoothing results are not meaningful.")
    from robustbench.utils import load_model as rb_load
    return rb_load(model_name=STUBS[name], dataset="cifar10", threat_model="Linf", model_dir="checkpoints")


def get_model(name, device="cpu"):
    """Returns an eval-mode model that takes [N,3,32,32] inputs in [0,1] (normalization inside)."""
    if name == "tiny":
        return TinyNet().to(device).eval()
    load_model = None
    if os.environ.get("PARTB_USE_STUB") != "1":
        try:
            from models.load import load_model
        except ImportError:
            load_model = None
    model = load_model(name) if load_model is not None else _stub(name)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
