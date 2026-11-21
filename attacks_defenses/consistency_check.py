"""Offline vs online consistency check (the 11/23 integration test).

Sends the same images through the API and through the offline path (same model, same
DEFENSES, same common/io decode) and checks that the predicted labels and probabilities match.

    # API running locally:  uvicorn service.app:app --port 8000
    python -m attacks_defenses.consistency_check --url http://localhost:8000 --n 20
    # against the cloud deployment
    python -m attacks_defenses.consistency_check --url http://<API_IP> --models baseline fast_at --n 50

--source auto (default) asks /health which models the API is serving. If they are C's random
stubs, the offline side loads the same stubs, so the plumbing can be checked before A's models exist.
Outputs results/consistency.csv; exit code 1 if any (model, defense) pair fails.
"""
import argparse
import csv
import os
import sys
from datetime import datetime

import requests
import torch
import torch.nn.functional as F

from attacks_defenses.defenses import DEFENSES
from common import io as image_io
from common.io import encode_png, load_cifar10_subset


def get_health(url):
    r = requests.get(url + "/health", timeout=10)
    r.raise_for_status()
    return r.json()


def offline_loader(source):
    if source == "stub":
        from service.stubs import load_model
        return lambda name: load_model(name).eval()
    from attacks_defenses.model_zoo import get_model
    return lambda name: get_model(name, "cpu")


@torch.no_grad()
def offline_probs(model, defense, png):
    x = image_io.decode(png)                        # exactly the API's decode path
    return F.softmax(model(DEFENSES[defense](x)), dim=1)[0]


def online_probs(session, url, model, defense, png, n=1):
    r = session.post(url + "/predict", params={"model": model, "defense": defense, "n": n},
                     files={"file": ("x.png", png, "image/png")}, timeout=60)
    r.raise_for_status()
    return torch.tensor(r.json()["probs"], dtype=torch.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--models", nargs="+", default=["baseline"])
    p.add_argument("--defenses", nargs="+", default=list(DEFENSES))
    p.add_argument("--n", type=int, default=20, help="number of test images")
    p.add_argument("--tol", type=float, default=1e-4, help="max allowed probability difference")
    p.add_argument("--source", choices=["auto", "stub", "real"], default="auto")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results/consistency.csv")
    args = p.parse_args()
    url = args.url.rstrip("/")
    torch.set_num_threads(1)                         # same as the API workers

    health = get_health(url)
    sources = health.get("sources", {})
    print("API /health sources:", sources)
    if "stub" in str(sources.get("defenses", "")):
        print("!! The API is using stub defenses: Part B is not deployed (is the PR merged and the image rebuilt?)")
    source = args.source
    if source == "auto":
        source = "stub" if "stub" in str(sources.get("models", "")) else "real"
    print(f"offline models: {source}")
    load = offline_loader(source)

    x, y, idx = load_cifar10_subset(args.n, args.data)
    pngs = [encode_png(img) for img in x]
    session = requests.Session()
    stamp = datetime.now().isoformat(timespec="seconds")
    summary, failed = [], False

    for mname in args.models:
        if mname not in health.get("models", []):
            print(f"-- skip {mname}: not loaded by the API")
            continue
        model = load(mname)
        for d in args.defenses:
            if d not in health.get("defenses", []):
                print(f"-- skip {mname}:{d}: defense not available in the API")
                continue
            agree, max_diff = 0, 0.0
            for png in pngs:
                off = offline_probs(model, d, png)
                on = online_probs(session, url, mname, d, png)
                agree += int(off.argmax() == on.argmax())
                max_diff = max(max_diff, (off - on).abs().max().item())
            ok = agree == len(pngs) and max_diff <= args.tol
            failed |= not ok
            row = dict(model=mname, defense=d, n_images=len(pngs), label_agreement=round(agree / len(pngs), 4),
                       max_prob_diff=f"{max_diff:.2e}", status="PASS" if ok else "FAIL",
                       offline_source=source, timestamp=stamp)
            summary.append(row)
            print(f"  {row['status']}  {mname:12s} {d:8s} labels {agree}/{len(pngs)}  max|dp|={max_diff:.2e}")

        if mname == "gaussian":                       # smoothing is random: check shape and sum only
            probs = online_probs(session, url, mname, "none", pngs[0], n=10)
            ok = len(probs) == 10 and abs(probs.sum().item() - 1) < 1e-4
            failed |= not ok
            print(f"  {'PASS' if ok else 'FAIL'}  gaussian n=10 smoothing response (10 vote shares summing to 1)")

    if summary:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        new = not os.path.exists(args.out)
        with open(args.out, "a", newline="") as f:
            w = csv.DictWriter(f, list(summary[0]))
            if new:
                w.writeheader()
            w.writerows(summary)
        print(f"written to {args.out}")
    print("ALL PASS" if not failed else "SOME CHECKS FAILED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
