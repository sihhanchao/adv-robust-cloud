"""Offline robustness evaluation. Appends one row per result to results/accuracy.csv.

Experiments:
  transforms  model x input-transform defense x eps:
              clean | pgd_oblivious (PGD on the undefended model, then defended) |
              bpda_pgd / pgd_true_grad (adaptive attack on defense+model)
  smoothing   Gaussian model with randomized smoothing: clean and EOT-PGD, each evaluated at N in N_LIST
  clean       clean accuracy of models (sanity check)

Attack strength check: --steps N (default 10) sets the number of PGD steps for the adaptive
attacks and EOT-PGD; the step size scales as 2.5 * eps / steps. Rows from a non-default run are
labelled e.g. bpda_pgd_s50 / eot_pgd_s50, so they sit next to the default rows in the same CSV.
If accuracy barely changes with more steps (and more --eot draws), the attack has converged.

Examples:
  python -m attacks_defenses.evaluate --exp transforms --models baseline
  python -m attacks_defenses.evaluate --exp smoothing --n 500
  python -m attacks_defenses.evaluate --exp smoothing --n 100 --steps 50 --eot 16     # strength check
  python -m attacks_defenses.evaluate --exp transforms --models tiny --n 32 --device cpu   # smoke test
"""
import argparse
import csv
import os
import time
from datetime import datetime

import torch

from attacks_defenses.adaptive import DefendedModel, attack_batched, eot_pgd, pgd
from attacks_defenses.defenses import DEFENSES, DIFFERENTIABLE
from attacks_defenses.model_zoo import get_model
from attacks_defenses.smoothing import smoothed_predict
from common.attack_config import EOT_SAMPLES, EPS_LIST, N_IMAGES, N_LIST, PGD_ALPHA_RATIO, PGD_STEPS, SIGMA
from common.io import dequantize, load_cifar10_subset, requantize

FIELDS = ["exp", "model", "defense", "attack", "eps", "n_rs", "eot", "n_images", "acc", "seconds", "timestamp"]


def log_row(path, row):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    row = {**row, "timestamp": datetime.now().isoformat(timespec="seconds")}
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})
    print("  " + "  ".join(f"{k}={row.get(k, '')}" for k in FIELDS[:9]))


@torch.no_grad()
def acc_defended(model, defense, x, y, bs, device):
    fn, correct = DEFENSES[defense], 0
    for i in range(0, len(x), bs):
        correct += (model(fn(x[i:i + bs].to(device))).argmax(1).cpu() == y[i:i + bs]).sum().item()
    return correct / len(x)


@torch.no_grad()
def acc_smoothed(model, x, y, n, sigma, bs, smooth_bs, device, seed=0):
    torch.manual_seed(seed)
    correct = 0
    for i in range(0, len(x), bs):
        pred, _ = smoothed_predict(model, x[i:i + bs].to(device), n, sigma, batch_size=smooth_bs)
        correct += (pred.cpu() == y[i:i + bs]).sum().item()
    return correct / len(x)


def oblivious_adv(model_name, model, eps, x, y, idx, args):
    """PGD examples made on the undefended model. Uses adv/{model}_pgd_{eps}.pt (10-step files) if
    present and --steps is the default; otherwise generates them with --steps."""
    path = os.path.join(args.adv_dir, f"{model_name}_pgd_{eps}.pt")
    if os.path.exists(path) and args.steps == PGD_STEPS:
        d = torch.load(path, map_location="cpu")
        if len(d["idx"]) < len(idx) or not torch.equal(d["idx"][:len(idx)], idx):
            raise ValueError(f"{path} was made on a different image subset")
        print(f"  using {path}")
        return dequantize(d["x_adv"][:len(idx)])
    print(f"  generating {args.steps}-step PGD on the undefended model")
    kw = attack_kwargs(args, eps)
    return requantize(attack_batched(lambda xb, yb: pgd(model, xb, yb, eps / 255, **kw), x, y, args.bs, args.device))


def attack_kwargs(args, eps):
    """PGD steps and step size for the adaptive attacks: alpha = 2.5 * eps / steps (eps/4 at 10 steps)."""
    return {"steps": args.steps, "alpha": eps / 255 * PGD_ALPHA_RATIO * PGD_STEPS / args.steps}


def attack_name(base, args):
    return base if args.steps == PGD_STEPS else f"{base}_s{args.steps}"


def run_transforms(args, x, y, idx):
    for mname in args.models:
        model = get_model(mname, args.device)
        print(f"== transforms: {mname}")
        obl = {}
        for d in args.defenses:
            t = time.time()
            base = dict(exp="transforms", model=mname, defense=d, n_images=len(x))
            log_row(args.out, {**base, "attack": "clean", "eps": 0,
                               "acc": round(acc_defended(model, d, x, y, args.bs, args.device), 4),
                               "seconds": round(time.time() - t, 1)})
            for eps in args.eps:
                t = time.time()
                if eps not in obl:
                    obl[eps] = oblivious_adv(mname, model, eps, x, y, idx, args)
                log_row(args.out, {**base, "attack": attack_name("pgd_oblivious", args), "eps": eps,
                                   "acc": round(acc_defended(model, d, obl[eps], y, args.bs, args.device), 4),
                                   "seconds": round(time.time() - t, 1)})
                if d == "none":
                    continue                               # adaptive == oblivious without a defense
                t = time.time()
                dm = DefendedModel(model, d, bpda_on=True)
                kw = attack_kwargs(args, eps)
                x_ad = requantize(attack_batched(lambda xb, yb: pgd(dm, xb, yb, eps / 255, **kw),
                                                 x, y, args.bs, args.device))
                log_row(args.out, {**base, "attack": attack_name("pgd_true_grad" if d in DIFFERENTIABLE else "bpda_pgd", args),
                                   "eps": eps,
                                   "acc": round(acc_defended(model, d, x_ad, y, args.bs, args.device), 4),
                                   "seconds": round(time.time() - t, 1)})


def run_smoothing(args, x, y, idx):
    model = get_model(args.smooth_model, args.device)
    print(f"== smoothing: {args.smooth_model}  sigma={args.sigma}  eot={args.eot}")
    base = dict(exp="smoothing", model=args.smooth_model, defense=f"rs_sigma{args.sigma}", n_images=len(x))
    for n in args.n_list:
        t = time.time()
        log_row(args.out, {**base, "attack": "clean", "eps": 0, "n_rs": n,
                           "acc": round(acc_smoothed(model, x, y, n, args.sigma, args.bs, args.smooth_bs, args.device), 4),
                           "seconds": round(time.time() - t, 1)})
    for eps in args.eps:
        t = time.time()
        x_adv = requantize(attack_batched(
            lambda xb, yb: eot_pgd(model, xb, yb, eps / 255, sigma=args.sigma, m=args.eot, **attack_kwargs(args, eps)),
            x, y, args.bs, args.device))
        gen_s = time.time() - t
        for n in args.n_list:
            t = time.time()
            log_row(args.out, {**base, "attack": attack_name("eot_pgd" if args.eot == EOT_SAMPLES else f"eot_pgd_m{args.eot}", args), "eps": eps, "n_rs": n, "eot": args.eot,
                               "acc": round(acc_smoothed(model, x_adv, y, n, args.sigma, args.bs, args.smooth_bs, args.device), 4),
                               "seconds": round(gen_s + time.time() - t, 1)})


def run_clean(args, x, y, idx):
    for mname in args.models:
        model = get_model(mname, args.device)
        log_row(args.out, dict(exp="clean", model=mname, defense="none", attack="clean", eps=0, n_images=len(x),
                               acc=round(acc_defended(model, "none", x, y, args.bs, args.device), 4)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", choices=["transforms", "smoothing", "clean"], required=True)
    p.add_argument("--models", nargs="+", default=["baseline"])
    p.add_argument("--defenses", nargs="+", default=list(DEFENSES))
    p.add_argument("--smooth-model", default="gaussian")
    p.add_argument("--eps", nargs="+", type=int, default=EPS_LIST)
    p.add_argument("--n-list", nargs="+", type=int, default=N_LIST)
    p.add_argument("--sigma", type=float, default=SIGMA)
    p.add_argument("--eot", type=int, default=EOT_SAMPLES)
    p.add_argument("--steps", type=int, default=PGD_STEPS,
                   help="PGD steps for the adaptive attacks and EOT-PGD (attack strength check)")
    p.add_argument("--n", type=int, default=N_IMAGES)
    p.add_argument("--bs", type=int, default=200)
    p.add_argument("--smooth-bs", type=int, default=2000, help="max noisy copies per forward pass")
    p.add_argument("--adv-dir", default="adv")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results/accuracy.csv")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    x, y, idx = load_cifar10_subset(args.n, args.data)
    {"transforms": run_transforms, "smoothing": run_smoothing, "clean": run_clean}[args.exp](args, x, y, idx)


if __name__ == "__main__":
    main()
