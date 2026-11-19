"""Generate white-box FGSM / PGD examples for one undefended model.

    python -m attacks_defenses.gen_pgd --model baseline
    python -m attacks_defenses.gen_pgd --model tiny --n 64 --device cpu      # smoke test

Writes adv/{model}_{attack}_{eps}.pt with x_adv (uint8 [N,3,32,32]), y, idx, cfg — the format
agreed with A. evaluate.py uses adv/{model}_pgd_{eps}.pt as the "oblivious PGD" input.
"""
import argparse
import os

import torch

from attacks_defenses.adaptive import attack_batched, fgsm, pgd
from attacks_defenses.model_zoo import get_model
from common.attack_config import (ATTACK_SEED, EPS_LIST, N_IMAGES, PGD_ALPHA_RATIO, PGD_RANDOM_START,
                                  PGD_STEPS, SUBSET_SEED)
from common.io import dequantize, load_cifar10_subset, quantize


@torch.no_grad()
def accuracy(model, x, y, device, bs=500):
    correct = 0
    for i in range(0, len(x), bs):
        correct += (model(x[i:i + bs].to(device)).argmax(1).cpu() == y[i:i + bs]).sum().item()
    return correct / len(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="baseline")
    p.add_argument("--attacks", nargs="+", default=["fgsm", "pgd"])
    p.add_argument("--eps", nargs="+", type=int, default=EPS_LIST)
    p.add_argument("--n", type=int, default=N_IMAGES)
    p.add_argument("--bs", type=int, default=250)
    p.add_argument("--out", default="adv")
    p.add_argument("--data", default="data")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    model = get_model(args.model, args.device)
    x, y, idx = load_cifar10_subset(args.n, args.data)
    print(f"[{args.model}] clean acc on {len(x)} images: {accuracy(model, x, y, args.device):.4f}")

    os.makedirs(args.out, exist_ok=True)
    for name in args.attacks:
        for eps in args.eps:
            e = eps / 255
            fn = (lambda xb, yb: fgsm(model, xb, yb, e)) if name == "fgsm" else (lambda xb, yb: pgd(model, xb, yb, e))
            x_adv = quantize(attack_batched(fn, x, y, args.bs, args.device, seed=ATTACK_SEED))

            acc = accuracy(model, dequantize(x_adv), y, args.device)
            linf = (x_adv.float() - (x * 255).round()).abs().max().item()
            print(f"  {name} eps={eps}/255  adv acc={acc:.4f}  max|delta|={linf:.0f}/255")
            assert linf <= eps, "perturbation left the eps ball"

            cfg = {"attack": name, "eps": eps, "subset_seed": SUBSET_SEED, "attack_seed": ATTACK_SEED}
            if name == "pgd":
                cfg.update(steps=PGD_STEPS, alpha_ratio=PGD_ALPHA_RATIO, random_start=PGD_RANDOM_START)
            torch.save({"x_adv": x_adv, "y": y, "idx": idx, "cfg": cfg},
                       os.path.join(args.out, f"{args.model}_{name}_{eps}.pt"))
    print("done")


if __name__ == "__main__":
    main()
