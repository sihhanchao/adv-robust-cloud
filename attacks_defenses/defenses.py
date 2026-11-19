"""Input-transformation defenses. Every defense maps a float tensor [N,3,H,W] in [0,1]
to a tensor of the same shape and range, on the same device.

For the API (C):
    from attacks_defenses.defenses import DEFENSES
    x = DEFENSES[defense_name](x)          # then model(x)
"""
import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def jpeg(x, quality):
    """JPEG compress + decompress each image (PIL). Not differentiable: attack it with BPDA."""
    device = x.device
    u = (x.detach().clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    out = []
    for img in u:
        buf = io.BytesIO()
        Image.fromarray(img.permute(1, 2, 0).numpy(), "RGB").save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        out.append(torch.from_numpy(np.array(Image.open(buf).convert("RGB"))).permute(2, 0, 1))
    return (torch.stack(out).float() / 255).to(device)


def bit_depth(x, bits):
    """Reduce each channel to 2**bits levels. Gradient is zero almost everywhere: attack it with BPDA."""
    levels = 2 ** bits - 1
    return torch.round(x.clamp(0, 1) * levels) / levels


def _gaussian_kernel(k, sigma, device, dtype):
    ax = torch.arange(k, device=device, dtype=dtype) - (k - 1) / 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return torch.outer(g, g).expand(3, 1, k, k).contiguous()


def gaussian_blur(x, k, sigma):
    """Depthwise Gaussian blur with reflect padding. Differentiable, so attack it with its real gradient."""
    w = _gaussian_kernel(k, sigma, x.device, x.dtype)
    p = k // 2
    return F.conv2d(F.pad(x, (p, p, p, p), mode="reflect"), w, groups=3)


DEFENSES = {
    "none": lambda x: x,
    "jpeg75": lambda x: jpeg(x, 75),
    "jpeg50": lambda x: jpeg(x, 50),
    "bit5": lambda x: bit_depth(x, 5),
    "bit4": lambda x: bit_depth(x, 4),
    "gauss3": lambda x: gaussian_blur(x, 3, 0.5),
    "gauss5": lambda x: gaussian_blur(x, 5, 0.7),
}

# Defenses whose real gradient can be used; the rest need BPDA.
DIFFERENTIABLE = {"none", "gauss3", "gauss5"}


def defend(name, x):
    return DEFENSES[name](x)
