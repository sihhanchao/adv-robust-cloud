"""Serving cost of the inference API (owner: C).

Turns measured throughput into the cost of serving requests on a VM:

    cost per 1,000 requests = VM price per hour / (throughput in req/s * 3600) * 1000

This is the operator's cost when the VM runs at the measured throughput the whole
hour. It counts the VM only (vCPU + memory); the boot disk, network egress and
the external IP are left out because they are small and do not depend on the defense.

Usage (from the repo root):

    # one number
    python -m service.cost --machine e2-standard-2 --rps 45.3

    # add cost columns to a load-test CSV (needs columns machine and throughput_rps)
    python -m service.cost --csv results/loadtest.csv --out results/loadtest_cost.csv

    # break-even between a one-time training cost and a per-request defense
    python -m service.cost --breakeven --train-usd 0.12 --base-per-1k 0.40 --defense-per-1k 3.10

Prices live in service/prices.json. Check them on the official pricing page and set
"verified": true before the final runs; until then every output carries a warning.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

PRICES_FILE = Path(__file__).with_name("prices.json")


def load_prices(path: Path = PRICES_FILE) -> dict:
    with open(path) as f:
        prices = json.load(f)
    if not prices.get("verified"):
        print(f"WARNING: prices in {path} are not verified yet; check them before the final runs",
              file=sys.stderr)
    return prices


def usd_per_1k(price_per_hour: float, throughput_rps: float) -> float:
    """USD to serve 1,000 requests on a VM that sustains throughput_rps."""
    if throughput_rps <= 0:
        raise ValueError("throughput must be positive")
    return price_per_hour / (throughput_rps * 3600.0) * 1000.0


def breakeven_requests(train_usd: float, base_per_1k: float, defense_per_1k: float) -> float:
    """Requests after which a one-time training cost is cheaper than a per-request defense.

    Training once (e.g. adversarial training) costs train_usd and then serves at the
    baseline cost. A per-request defense (e.g. randomized smoothing) has no training
    cost but serves at defense_per_1k. Returns inf if the defense is not more expensive
    per request, because then training never pays off on serving cost alone.
    """
    extra_per_request = (defense_per_1k - base_per_1k) / 1000.0
    if extra_per_request <= 0:
        return math.inf
    return train_usd / extra_per_request


def annotate_csv(src: Path, dst: Path, prices: dict) -> int:
    table = prices["usd_per_hour"]
    with open(src, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{src} is empty")
    for col in ("machine", "throughput_rps"):
        if col not in rows[0]:
            raise SystemExit(f"{src} needs a {col!r} column")
    for r in rows:
        machine = r["machine"]
        if machine not in table:
            raise SystemExit(f"no price for machine {machine!r} in {PRICES_FILE.name}")
        price = table[machine]
        rps = float(r["throughput_rps"])
        r["usd_per_hour"] = price
        r["usd_per_1k_requests"] = round(usd_per_1k(price, rps), 6) if rps > 0 else ""
        r["price_source"] = prices.get("source", "")
        r["price_verified"] = prices.get("verified", False)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--machine", help="e.g. e2-standard-2")
    p.add_argument("--rps", type=float, help="measured throughput, requests per second")
    p.add_argument("--csv", type=Path, help="load-test CSV to annotate")
    p.add_argument("--out", type=Path, help="output CSV (default: <csv>_cost.csv)")
    p.add_argument("--breakeven", action="store_true")
    p.add_argument("--train-usd", type=float)
    p.add_argument("--base-per-1k", type=float)
    p.add_argument("--defense-per-1k", type=float)
    p.add_argument("--prices", type=Path, default=PRICES_FILE)
    a = p.parse_args(argv)

    if a.breakeven:
        if None in (a.train_usd, a.base_per_1k, a.defense_per_1k):
            p.error("--breakeven needs --train-usd, --base-per-1k and --defense-per-1k")
        n = breakeven_requests(a.train_usd, a.base_per_1k, a.defense_per_1k)
        print("never (the defense is not more expensive per request)" if math.isinf(n)
              else f"break-even after {n:,.0f} requests")
        return

    prices = load_prices(a.prices)
    if a.csv:
        out = a.out or a.csv.with_name(a.csv.stem + "_cost.csv")
        n = annotate_csv(a.csv, out, prices)
        print(f"wrote {n} rows to {out}")
        return

    if not (a.machine and a.rps):
        p.error("give --machine and --rps, or --csv, or --breakeven")
    price = prices["usd_per_hour"].get(a.machine)
    if price is None:
        p.error(f"no price for {a.machine!r}; known: {sorted(prices['usd_per_hour'])}")
    print(f"{a.machine}: ${price}/h at {a.rps} req/s -> ${usd_per_1k(price, a.rps):.6f} per 1,000 requests")
    print(f"price source: {prices.get('source', '')}")


if __name__ == "__main__":
    main()
