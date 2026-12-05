"""Break-even between defenses: one-time training cost vs per-request serving cost (owner: C).

Each defense option has
    total cost(Q requests) = training cost of its model + serving cost per request * Q

fast_at pays more up front (adversarial training) but serves one forward pass per
request; randomized smoothing (gaussian model, N noise samples) trains cheaply but
serves N forward passes per request. The break-even point is the Q where two
options cost the same:
    Q* = (train_a - train_b) / (serve_b - serve_a)      (per request)

Default comparison, from results/partb_results.md: smoothing N = 10 vs fast_at at
eps = 2/255, where their robust accuracy is about the same; N = 1 as a cheaper
sensitivity point.

    # training costs from A's CSV
    python -m loadtest.breakeven results/loadtest_e2-2.csv --train-cost-csv results/train_cost.csv
    # or given by hand, model=USD
    python -m loadtest.breakeven results/loadtest_e2-2.csv --train-usd fast_at=0.42 gaussian=0.15

Writes results/breakeven.csv and, with --plot, results/figures/loadtest/breakeven_{machine}.png.
Serving cost uses each option's peak throughput on --machine and service/prices.json.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from loadtest.common import accuracy, config_label, load_accuracy, peak_rows, read_runs
from service.cost import load_prices, usd_per_1k

DEFAULT_OPTIONS = ["fast_at:none:1", "gaussian:none:10", "gaussian:none:1"]
Q_POINTS = [10**4, 10**5, 10**6, 10**7, 10**8]


def parse_option(text: str) -> tuple:
    parts = text.split(":")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"{text!r}: use model:defense:n, e.g. gaussian:none:10")
    return parts[0], parts[1], int(parts[2])


def read_train_costs(path: Path, model_col: str, usd_col: str) -> dict[str, float]:
    """Training cost per model from A's CSV. If a model appears more than once, the last row wins."""
    with open(path, newline="") as f:
        # Strip padding: A's file is aligned with spaces ("model,     gpu, ...").
        rows = [{k.strip(): (v or "").strip() for k, v in r.items()}
                for r in csv.DictReader(f, skipinitialspace=True)]
    if not rows:
        raise SystemExit(f"{path} is empty")
    for col in (model_col, usd_col):
        if col not in rows[0]:
            raise SystemExit(f"{path} has no column {col!r} (columns: {list(rows[0])}); "
                             "use --train-model-col / --train-usd-col")
    return {r[model_col]: float(r[usd_col]) for r in rows if r[usd_col] not in ("", None)}


def crossover(a: dict, b: dict) -> float | None:
    """Requests after which option a becomes cheaper than option b (None if it never does,
    0 if a is never more expensive)."""
    d_train = a["train_usd"] - b["train_usd"]          # extra up-front cost of a
    d_serve = (b["usd_per_1k"] - a["usd_per_1k"]) / 1000  # per-request saving of a
    if d_train <= 0 and d_serve >= 0:
        return 0.0
    if d_serve <= 0:
        return None
    return d_train / d_serve


def fmt_q(q: float | None) -> str:
    if q is None:
        return "never"
    if q == 0:
        return "always"
    return f"{q:,.0f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path, nargs="+", help="run_bench CSVs")
    ap.add_argument("--machine", default="e2-standard-2")
    ap.add_argument("--options", type=parse_option, nargs="+", default=[parse_option(o) for o in DEFAULT_OPTIONS],
                    help="model:defense:n; the first is the reference (default: %(default)s)")
    ap.add_argument("--train-cost-csv", type=Path)
    ap.add_argument("--train-model-col", default="model")
    ap.add_argument("--train-usd-col", default="usd")
    ap.add_argument("--train-usd", nargs="+", default=[], metavar="MODEL=USD",
                    help="training cost by hand; overrides the CSV")
    ap.add_argument("--accuracy", type=Path, default=Path("results/accuracy.csv"))
    ap.add_argument("--eps", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("results/breakeven.csv"))
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--fig-dir", type=Path, default=Path("results/figures/loadtest"))
    args = ap.parse_args()

    train = read_train_costs(args.train_cost_csv, args.train_model_col, args.train_usd_col) if args.train_cost_csv else {}
    for item in args.train_usd:
        model, _, usd = item.partition("=")
        train[model] = float(usd)

    prices = load_prices()
    price = prices["usd_per_hour"].get(args.machine)
    if price is None:
        raise SystemExit(f"no price for {args.machine!r} in service/prices.json")
    peak = peak_rows(read_runs(args.csv))
    acc_rows = load_accuracy(args.accuracy)

    opts = []
    for cfg in args.options:
        r = peak.get((args.machine, cfg))
        if r is None:
            raise SystemExit(f"no load-test run for {cfg} on {args.machine}")
        if cfg[0] not in train:
            raise SystemExit(f"no training cost for model {cfg[0]!r}; give --train-cost-csv or --train-usd {cfg[0]}=USD")
        opts.append({
            "option": config_label(*cfg), "model": cfg[0], "defense": cfg[1], "n": cfg[2],
            "machine": args.machine, "train_usd": train[cfg[0]],
            "peak_rps": round(r["throughput_rps"], 2),
            "usd_per_1k": usd_per_1k(price, r["throughput_rps"]),
            "clean_acc": accuracy(acc_rows, *cfg, 0),
            f"robust_acc_eps{args.eps}": accuracy(acc_rows, *cfg, args.eps),
        })

    ref = opts[0]
    rows = []
    for o in opts:
        row = dict(o)
        row["usd_per_1k"] = round(o["usd_per_1k"], 6)
        for q in Q_POINTS:
            row[f"total_usd_{q:.0e}".replace("+0", "")] = round(o["train_usd"] + o["usd_per_1k"] * q / 1000, 4)
        if o is ref:
            row["breakeven_vs_ref"] = ""
        else:
            # Requests after which the reference (e.g. fast_at) becomes the cheaper choice.
            row["breakeven_vs_ref"] = fmt_q(crossover(ref, o))
        rob = o[f"robust_acc_eps{args.eps}"]
        row["usd_per_1M_per_robust_point"] = (round(o["usd_per_1k"] * 1000 / (rob * 100), 6) if rob else "")
        row["price_verified"] = prices.get("verified", False)
        rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\nMachine {args.machine} at ${price}/h; reference = {ref['option']}\n")
    print(f"{'option':<18}{'train $':>10}{'$/1k req':>12}{'robust acc':>12}   break-even vs {ref['option']}")
    for r in rows:
        rob = r[f"robust_acc_eps{args.eps}"]
        rob_s = f"{rob:.1%}" if rob is not None else "n/a"
        print(f"{r['option']:<18}{r['train_usd']:>10.4f}{r['usd_per_1k']:>12.6f}{rob_s:>12}   "
              f"{r['breakeven_vs_ref'] or '(reference)'}")
    print(f"\nbreak-even = requests after which {ref['option']} is cheaper in total; "
          f"'never' = it stays more expensive, 'always' = it is never more expensive.")
    print(f"wrote {args.out}")

    if args.plot:
        plot(opts, args)


def plot(opts, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from loadtest.plot_results import INK, SERIES  # also applies the shared style

    qs = [10 ** (k / 10) for k in range(30, 91)]  # 1e3 .. 1e9
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for j, o in enumerate(opts):
        ax.plot(qs, [o["train_usd"] + o["usd_per_1k"] * q / 1000 for q in qs],
                color=SERIES[j % len(SERIES)], lw=2, label=o["option"])
    ref = opts[0]
    for j, o in enumerate(opts[1:], 1):
        q = crossover(ref, o)
        if q and q > 0:
            y = ref["train_usd"] + ref["usd_per_1k"] * q / 1000
            ax.plot([q], [y], "o", ms=8, color=SERIES[j % len(SERIES)], mec="white", mew=2, zorder=3)
            ax.annotate(f"{q:,.0f} requests", (q, y), xytext=(8, -14), textcoords="offset points",
                        fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("requests served")
    ax.set_ylabel("total cost, USD (training + serving)")
    ax.set_title(f"Break-even on {args.machine}")
    ax.legend(loc="upper left")
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    path = args.fig_dir / f"breakeven_{args.machine}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
