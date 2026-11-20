"""Smoke tests for Part B. No dataset download and no real weights: a tiny random CNN and random images.

    python -m pytest tests -q          # or: python tests/test_partb.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from attacks_defenses.adaptive import DefendedModel, attack_batched, eot_pgd, fgsm, pgd  # noqa: E402
from attacks_defenses.certify import ABSTAIN, certify, lower_conf_bound  # noqa: E402
from attacks_defenses.defenses import DEFENSES, DIFFERENTIABLE  # noqa: E402
from attacks_defenses.model_zoo import TinyNet  # noqa: E402
from attacks_defenses.smoothing import smoothed_predict  # noqa: E402
from common.attack_config import fixed_subset_indices  # noqa: E402
from common.io import decode, decode_npy, decode_png, dequantize, encode_npy, encode_png, quantize, requantize  # noqa: E402

torch.manual_seed(0)
MODEL = TinyNet().eval()
X = requantize(torch.rand(8, 3, 32, 32))
Y = torch.randint(0, 10, (8,))


def test_subset_is_prefix_and_fixed():
    a, b = fixed_subset_indices(500), fixed_subset_indices(2000)
    assert torch.equal(a, b[:500]) and torch.equal(b, fixed_subset_indices(2000))
    assert len(set(b.tolist())) == 2000


def test_io_roundtrip():
    assert torch.equal(dequantize(quantize(X)), X)
    assert torch.equal(decode_png(encode_png(X[0])), X[:1])
    assert torch.equal(decode_npy(encode_npy(X[0])), X[:1])
    assert torch.equal(decode(encode_png(X[0])), X[:1])
    assert torch.equal(decode(encode_npy(X[:1])), X[:1])


def test_defenses_shape_range():
    for name, fn in DEFENSES.items():
        out = fn(X)
        assert out.shape == X.shape, name
        assert out.min() >= 0 and out.max() <= 1, name
    assert (DEFENSES["jpeg50"](X) - X).abs().max() > 0
    assert len(torch.unique(DEFENSES["bit4"](X))) <= 16


def test_gradients_flow():
    for name in DEFENSES:
        x = X.clone().requires_grad_(True)
        DefendedModel(MODEL, name, bpda_on=True)(x).sum().backward()
        assert x.grad is not None and x.grad.abs().sum() > 0, f"no gradient through {name}"
    assert {"gauss3", "gauss5"} <= DIFFERENTIABLE


def test_pgd_stays_in_ball():
    for eps in (2, 8):
        e = eps / 255
        for adv in (pgd(MODEL, X, Y, e), fgsm(MODEL, X, Y, e)):
            q = requantize(adv)
            assert (q - X).abs().max() <= e + 1e-6
            assert q.min() >= 0 and q.max() <= 1


def test_bpda_attack_runs():
    dm = DefendedModel(MODEL, "jpeg75")
    adv = requantize(attack_batched(lambda xb, yb: pgd(dm, xb, yb, 8 / 255), X, Y, bs=4, device="cpu"))
    assert (adv - X).abs().max() <= 8 / 255 + 1e-6


def test_smoothing():
    for n in (1, 10, 100):
        label, frac = smoothed_predict(MODEL, X, n, batch_size=64)
        assert label.shape == (8,) and frac.shape == (8, 10)
        assert torch.allclose(frac.sum(1), torch.ones(8))
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    assert torch.equal(smoothed_predict(MODEL, X, 20, generator=g1)[1], smoothed_predict(MODEL, X, 20, generator=g2)[1])


def test_eot_pgd_runs():
    adv = eot_pgd(MODEL, X, Y, 4 / 255, m=4, steps=3)
    assert (adv - X).abs().max() <= 4 / 255 + 1e-6


def test_certify():
    assert lower_conf_bound(0, 100, 0.001) == 0.0
    assert 0.9 < lower_conf_bound(10_000, 10_000, 0.001) < 1.0
    pred, radius = certify(MODEL, X[:1], n0=20, n=200, sigma=0.25, alpha=0.001, batch_size=100)
    assert pred == ABSTAIN or (0 <= pred < 10 and radius >= 0)


def test_blackbox_local():
    try:
        import torchattacks  # noqa: F401
    except ImportError:
        print("torchattacks not installed, skipping black-box test")
        return
    from attacks_defenses.blackbox import LocalModel, attack_one
    wrapper = LocalModel(MODEL, "none").eval()
    r = attack_one(wrapper, X[:1], Y[:1], eps=8, max_queries=50, seed=0)
    assert r["queries"] >= 1 and r["clean_correct"] in (0, 1)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
    print("all tests passed")
