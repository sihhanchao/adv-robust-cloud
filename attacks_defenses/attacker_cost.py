"""Attacker cost from the black-box results (stretch goal).

    python -m attacks_defenses.attacker_cost --price-per-1k 1.50 --price-source "Google Cloud Vision, label detection, list price, accessed 2026-12-05"
    python -m attacks_defenses.attacker_cost --price-per-1k 1.50 --price-source "..." --rate-limit-rps 5

Look up the current public price yourself and cite it in --price-source; there is no default.
Per target it reports:
  queries_per_success   all queries spent (including failed attempts) / number of successful attacks
  usd_per_success       queries_per_success * price
  minutes_per_success   only with --rate-limit-rps: time an attacker needs at that request rate
"""
import argparse
import csv
import os
from collections import defaultdict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images-csv", default="results/blackbox_images.csv")
    p.add_argument("--mode", default="api", help="use rows from 'api' or 'local' runs")
    p.add_argument("--price-per-1k", type=float, required=True, help="USD per 1,000 API requests")
    p.add_argument("--price-source", required=True)
    p.add_argument("--rate-limit-rps", type=float, default=None)
    p.add_argument("--out", default="results/attacker_cost.csv")
    args = p.parse_args()

    groups = defaultdict(list)
    with open(args.images_csv) as f:
        for r in csv.DictReader(f):
            if r["mode"] == args.mode:
                groups[(r["target"], r["eps"])].append(r)
    if not groups:
        raise SystemExit(f"no rows with mode={args.mode} in {args.images_csv}")

    out = []
    for (target, eps), rows in groups.items():
        total_q = sum(int(r["queries"]) for r in rows)
        succ = [r for r in rows if r["success"] == "1"]
        qps = total_q / len(succ) if succ else float("inf")
        row = dict(target=target, eps=eps, n_images=len(rows), successes=len(succ), total_queries=total_q,
                   queries_per_success=round(qps, 1),
                   usd_per_success=round(qps * args.price_per_1k / 1000, 4) if succ else "",
                   usd_per_1k_requests=args.price_per_1k, price_source=args.price_source)
        if args.rate_limit_rps:
            row["rate_limit_rps"] = args.rate_limit_rps
            row["minutes_per_success"] = round(qps / args.rate_limit_rps / 60, 2) if succ else ""
        out.append(row)
        print(row)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
