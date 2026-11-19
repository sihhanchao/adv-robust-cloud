"""L2 certification for randomized smoothing (Cohen et al. 2019, CERTIFY). Stretch goal; run on a GPU.

    python -m attacks_defenses.certify --model gaussian            # 500 images, n=10,000 (Kaggle GPU)
    python -m attacks_defenses.certify --model tiny --n-images 5 --n 200 --device cpu   # smoke test

Outputs results/certify_images.csv and results/certify_summary.csv (certified accuracy at each radius,
with the L-inf eps that the L2 ball contains: eps = r / sqrt(3*32*32)).
"""
import argparse
import csv
import math
import os
import time

import torch
from scipy.stats import beta, norm

from attacks_defenses.model_zoo import get_model
from attacks_defenses.smoothing import sample_counts
from common.attack_config import CERT_ALPHA, CERT_N, CERT_N0, CERT_N_IMAGES, SIGMA
from common.io import load_cifar10_subset

ABSTAIN = -1
DIM = 3 * 32 * 32


def lower_conf_bound(k, n, alpha):
    """One-sided (1 - alpha) Clopper-Pearson lower bound on a binomial proportion."""
    return 0.0 if k == 0 else float(beta.ppf(alpha, k, n - k + 1))


def certify(model, x, n0, n, sigma, alpha, batch_size):
    """x: [1,3,H,W]. Returns (predicted class or ABSTAIN, L2 radius)."""
    c_hat = int(sample_counts(model, x, n0, sigma, batch_size).argmax(1).item())
    counts = sample_counts(model, x, n, sigma, batch_size)[0]
    p_a = lower_conf_bound(int(counts[c_hat].item()), n, alpha)
    if p_a < 0.5:
        return ABSTAIN, 0.0
    return c_hat, sigma * float(norm.ppf(p_a))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gaussian")
    p.add_argument("--sigma", type=float, default=SIGMA)
    p.add_argument("--n-images", type=int, default=CERT_N_IMAGES)
    p.add_argument("--n0", type=int, default=CERT_N0)
    p.add_argument("--n", type=int, default=CERT_N)
    p.add_argument("--alpha", type=float, default=CERT_ALPHA)
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--radii", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75])
    p.add_argument("--data", default="data")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(0)
    model = get_model(args.model, args.device)
    x, y, idx = load_cifar10_subset(args.n_images, args.data)
    os.makedirs(args.out_dir, exist_ok=True)

    rows = []
    for i in range(len(x)):
        t = time.time()
        pred, radius = certify(model, x[i:i + 1].to(args.device), args.n0, args.n, args.sigma, args.alpha, args.batch)
        rows.append(dict(idx=int(idx[i]), label=int(y[i]), predict=pred, radius=round(radius, 4),
                         correct=int(pred == int(y[i])), seconds=round(time.time() - t, 3)))
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(x)}  last radius={radius:.3f}")
    with open(os.path.join(args.out_dir, "certify_images.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for r in args.radii:
        acc = sum(1 for row in rows if row["correct"] and row["radius"] >= r) / len(rows)
        eps_linf = r / math.sqrt(DIM)
        summary.append(dict(model=args.model, sigma=args.sigma, n=args.n, alpha=args.alpha, n_images=len(rows),
                            radius_l2=r, linf_eps=round(eps_linf, 5), linf_eps_x255=round(eps_linf * 255, 2),
                            certified_acc=round(acc, 4)))
        print(f"  r={r:.2f} (L-inf eps={eps_linf * 255:.2f}/255): certified acc={acc:.4f}")
    with open(os.path.join(args.out_dir, "certify_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(summary[0]))
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()
