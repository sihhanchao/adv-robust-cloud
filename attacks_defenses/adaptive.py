"""White-box attacks: PGD/FGSM, BPDA for non-differentiable defenses, EOT-PGD for randomized smoothing."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from attacks_defenses.defenses import DEFENSES, DIFFERENTIABLE
from common.attack_config import (ATTACK_SEED, EOT_SAMPLES, PGD_ALPHA_RATIO, PGD_RANDOM_START,
                                  PGD_STEPS, SIGMA)


class _BPDAIdentity(torch.autograd.Function):
    """Forward: run the real (non-differentiable) defense. Backward: pass the gradient straight through."""

    @staticmethod
    def forward(ctx, x, fn):
        with torch.no_grad():
            return fn(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def bpda(fn):
    """Wrap a defense so gradients flow through it as if it were the identity."""
    return lambda x: _BPDAIdentity.apply(x, fn)


class DefendedModel(nn.Module):
    """model(defense(x)). With bpda=True, non-differentiable defenses use the BPDA identity gradient;
    differentiable ones (Gaussian blur) always use their true gradient."""

    def __init__(self, model, defense, bpda_on=True):
        super().__init__()
        self.model = model
        self.defense = defense
        fn = DEFENSES[defense]
        self.fn = bpda(fn) if (bpda_on and defense not in DIFFERENTIABLE) else fn

    def forward(self, x):
        return self.model(self.fn(x))


class NoisyAvgModel(nn.Module):
    """EOT wrapper for randomized smoothing: returns log of the softmax averaged over m noise draws
    (the SmoothAdv-style objective). Cross-entropy on this output is the EOT loss."""

    def __init__(self, model, sigma=SIGMA, m=EOT_SAMPLES):
        super().__init__()
        self.model, self.sigma, self.m = model, sigma, m

    def forward(self, x):
        b = x.shape[0]
        xr = x.repeat_interleave(self.m, dim=0)
        logits = self.model(xr + torch.randn_like(xr) * self.sigma)
        p = F.softmax(logits, dim=1).view(b, self.m, -1).mean(1)
        return torch.log(p.clamp_min(1e-12))


def pgd(model, x, y, eps, alpha=None, steps=PGD_STEPS, random_start=PGD_RANDOM_START):
    """L-inf untargeted PGD. eps and alpha are in [0,1] units (e.g. 8/255). Returns float x_adv."""
    if alpha is None:
        alpha = eps * PGD_ALPHA_RATIO
    x = x.detach()
    if random_start:
        x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    else:
        x_adv = x.clone()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), y)
        grad, = torch.autograd.grad(loss, x_adv)
        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1)
    return x_adv.detach()


def fgsm(model, x, y, eps):
    return pgd(model, x, y, eps, alpha=eps, steps=1, random_start=False)


def eot_pgd(model, x, y, eps, sigma=SIGMA, m=EOT_SAMPLES, **kw):
    return pgd(NoisyAvgModel(model, sigma, m), x, y, eps, **kw)


def attack_batched(attack_fn, x, y, bs, device, seed=ATTACK_SEED):
    """Run attack_fn(xb, yb) over batches with a fixed seed. Returns float x_adv on CPU."""
    torch.manual_seed(seed)
    out = []
    for i in range(0, len(x), bs):
        out.append(attack_fn(x[i:i + bs].to(device), y[i:i + bs].to(device)).cpu())
    return torch.cat(out)
