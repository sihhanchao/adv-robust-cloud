"""Square attack (score-based black box) against the deployed API or a local stand-in.

Each image is attacked on its own so its query count is exact. The attacker only sees
the class probabilities, sent as lossless PNG, exactly like a real client.

    # against C's API (from the whitelisted attack VM)
    python -m attacks_defenses.blackbox --url http://10.128.0.5 --targets baseline:none baseline:jpeg75 fast_at:none
    # offline dry run, same code path minus HTTP
    python -m attacks_defenses.blackbox --targets baseline:none --n 20 --device cpu

Randomized smoothing is not attacked here: its outputs are random, so query counts are hard to interpret.
Outputs: results/blackbox_images.csv (one row per image) and results/blackbox_summary.csv.
"""
import argparse
import csv
import os
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F

from attacks_defenses.defenses import DEFENSES
from attacks_defenses.model_zoo import get_model
from common.attack_config import SQUARE_EPS, SQUARE_MAX_QUERIES, SQUARE_N_IMAGES, SQUARE_P_INIT
from common.io import encode_npy, encode_png, load_cifar10_subset, requantize


class _QueryCounter(nn.Module):
    def __init__(self):
        super().__init__()
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)   # lets torchattacks find a device
        self.queries = 0
        self.rate_limited = 0


class APIModel(_QueryCounter):
    """Calls POST {url}/predict?model=&defense=&n= with one image per request; returns log-probabilities."""

    def __init__(self, url, model, defense, n=1, fmt="png", field="file", timeout=30, max_retries=8):
        super().__init__()
        import requests
        self.session = requests.Session()
        self.url = url.rstrip("/") + "/predict"
        self.params = {"model": model, "defense": defense, "n": n}
        self.fmt, self.field, self.timeout, self.max_retries = fmt, field, timeout, max_retries

    def _query(self, img):
        data = encode_png(img) if self.fmt == "png" else encode_npy(img)
        mime = "image/png" if self.fmt == "png" else "application/octet-stream"
        for attempt in range(self.max_retries):
            r = self.session.post(self.url, params=self.params, timeout=self.timeout,
                                  files={self.field: (f"x.{self.fmt}", data, mime)})
            if r.status_code == 429:                      # rate limited: should not happen from a whitelisted VM
                self.rate_limited += 1
                time.sleep(min(2 ** attempt * 0.1, 5))
                continue
            r.raise_for_status()
            self.queries += 1
            return torch.tensor(r.json()["probs"], dtype=torch.float32)
        raise RuntimeError("too many 429 responses; is this machine on the whitelist?")

    @torch.no_grad()
    def forward(self, x):
        probs = torch.stack([self._query(img) for img in x.detach().cpu()])
        return torch.log(probs.clamp_min(1e-12)).to(x.device)


class LocalModel(_QueryCounter):
    """Offline stand-in for the API: quantize to 8 bits, apply the defense, return log-softmax."""

    def __init__(self, model, defense):
        super().__init__()
        self.model, self.fn = model, DEFENSES[defense]

    @torch.no_grad()
    def forward(self, x):
        self.queries += x.shape[0]
        return F.log_softmax(self.model(self.fn(requantize(x))), dim=1)


def attack_one(wrapper, x1, y1, eps, max_queries, seed):
    import torchattacks
    q0 = wrapper.queries
    if wrapper(x1).argmax(1).item() != y1.item():
        return dict(clean_correct=0, success="", queries=wrapper.queries - q0)
    atk = torchattacks.Square(wrapper, norm="Linf", eps=eps / 255, n_queries=max_queries, n_restarts=1,
                              p_init=SQUARE_P_INIT, loss="margin", resc_schedule=True, seed=seed, verbose=False)
    x_adv = requantize(atk(x1, y1))
    used = wrapper.queries - q0
    success = int(wrapper(x_adv).argmax(1).item() != y1.item())      # verification query, not counted
    return dict(clean_correct=1, success=success, queries=used)


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default=None, help="API base URL; omit to attack a local stand-in")
    p.add_argument("--targets", nargs="+", default=["baseline:none"], help="model:defense pairs")
    p.add_argument("--n", type=int, default=SQUARE_N_IMAGES)
    p.add_argument("--eps", type=int, default=SQUARE_EPS)
    p.add_argument("--max-queries", type=int, default=SQUARE_MAX_QUERIES)
    p.add_argument("--fmt", choices=["png", "npy"], default="png")
    p.add_argument("--field", default="file", help="multipart field name the API expects")
    p.add_argument("--data", default="data")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    x, y, idx = load_cifar10_subset(args.n, args.data)
    stamp = datetime.now().isoformat(timespec="seconds")
    for target in args.targets:
        mname, defense = target.split(":")
        if args.url:
            wrapper = APIModel(args.url, mname, defense, fmt=args.fmt, field=args.field)
        else:
            wrapper = LocalModel(get_model(mname, args.device), defense)
        wrapper = wrapper.to(args.device).eval()
        mode = "api" if args.url else "local"
        print(f"== {target} ({mode}) eps={args.eps}/255 max_queries={args.max_queries}")

        rows, t_all = [], time.time()
        for i in range(len(x)):
            t = time.time()
            r = attack_one(wrapper, x[i:i + 1].to(args.device), y[i:i + 1].to(args.device),
                           args.eps, args.max_queries, seed=i)
            rows.append(dict(target=target, mode=mode, eps=args.eps, idx=int(idx[i]), label=int(y[i]), **r,
                             seconds=round(time.time() - t, 2), timestamp=stamp))
            print(f"  [{i + 1}/{len(x)}] correct={r['clean_correct']} success={r['success']} queries={r['queries']}")
        write_csv(os.path.join(args.out_dir, "blackbox_images.csv"), rows)

        correct = [r for r in rows if r["clean_correct"]]
        succ = [r for r in correct if r["success"] == 1]
        summary = dict(
            target=target, mode=mode, eps=args.eps, max_queries=args.max_queries, n_images=len(rows),
            clean_acc=round(len(correct) / len(rows), 4),
            attack_success_rate=round(len(succ) / max(1, len(correct)), 4),
            robust_acc=round((len(correct) - len(succ)) / len(rows), 4),
            mean_queries_success=round(sum(r["queries"] for r in succ) / max(1, len(succ)), 1),
            median_queries_success=sorted(r["queries"] for r in succ)[len(succ) // 2] if succ else "",
            total_queries=sum(r["queries"] for r in rows),
            rate_limited_responses=wrapper.rate_limited,
            wall_seconds=round(time.time() - t_all, 1), timestamp=stamp)
        write_csv(os.path.join(args.out_dir, "blackbox_summary.csv"), [summary])
        print("  summary:", summary)


if __name__ == "__main__":
    main()
