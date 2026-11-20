"""Randomized smoothing prediction (Cohen et al. 2019), shared by offline evaluation and the API.

For the API (C):
    from attacks_defenses.smoothing import smoothed_predict
    label, frac = smoothed_predict(model, x, n=N)      # x: [1,3,32,32] in [0,1]
    probs = frac[0].tolist()                           # vote fractions, returned as "probs"
"""
import torch
import torch.nn.functional as F

from common.attack_config import NUM_CLASSES, SIGMA


@torch.no_grad()
def sample_counts(model, x, n, sigma=SIGMA, batch_size=2000, num_classes=NUM_CLASSES, generator=None):
    """Votes of the base classifier on n noisy copies of each image. x: [B,3,H,W]. Returns counts [B,C]."""
    model.eval()
    b = x.shape[0]
    counts = torch.zeros(b, num_classes, device=x.device)
    remaining = n
    while remaining > 0:
        k = min(remaining, max(1, batch_size // b))
        xr = x.repeat_interleave(k, dim=0)
        noise = torch.randn(xr.shape, device=x.device, dtype=x.dtype, generator=generator) * sigma
        pred = model(xr + noise).argmax(1).view(b, k)
        counts += F.one_hot(pred, num_classes).sum(1).to(counts.dtype)
        remaining -= k
    return counts


@torch.no_grad()
def smoothed_predict(model, x, n, sigma=SIGMA, batch_size=2000, num_classes=NUM_CLASSES, generator=None):
    """Majority vote over n Gaussian-noise copies (one batched forward when B*n <= batch_size).

    Returns (labels [B] long, vote fractions [B,C] float). Noise is not clipped to [0,1],
    matching how the Gaussian model is trained. A generator, if given, must be on x's device.
    """
    counts = sample_counts(model, x, n, sigma, batch_size, num_classes, generator)
    frac = counts / n
    return frac.argmax(1), frac
