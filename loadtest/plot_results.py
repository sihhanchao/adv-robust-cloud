"""Figures and a summary table for the system and cost analysis (owner: C).

    python -m loadtest.plot_results results/loadtest_e2-2.csv results/loadtest_e2-4.csv ...

Reads one or more run_bench CSVs (or join_cpu output; the CPU figure appears when the
cpu columns are there). If a setting was run more than once, the latest row wins.
Writes to results/figures/loadtest/ (change with --out-dir):

  throughput_{machine}.png         throughput per configuration and concurrency
  latency_{machine}.png            p50 latency (bars) and p95 (ticks) per configuration and concurrency
  smoothing_vs_n_{machine}.png     smoothing latency and throughput as N grows (needs the smoothing preset)
  cpu_{machine}.png                API CPU use per configuration (needs join_cpu output)
  cost_per_1k.png                  USD per 1,000 requests per configuration, one bar per machine
  summary.csv / summary.md         the numbers behind the figures (the table view)

Cost uses each configuration's peak throughput on that machine (the highest of its
concurrency levels), i.e. the VM's capacity, and the prices in service/prices.json.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from loadtest.common import (accuracy, cfg_of, config_label, config_rank,  # noqa: E402
                             load_accuracy, peak_rows, read_runs)
from service.cost import load_prices, usd_per_1k  # noqa: E402

# Categorical slots 1-3 of the reference palette (validated: CVD and normal-vision
# separation pass on white). Contrast is below 3:1 for slots 2-3, so every figure
# has a legend and summary.md is the table view.
SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def machine_sort_key(m: str):
    try:
        return (0, int(m.rsplit("-", 1)[1]))
    except (IndexError, ValueError):
        return (1, m)


def grouped_bars(ax, groups: list[str], series: list[str], value, colors, label_fmt=None):
    """Bars for each (group, series); value(group_i, series_j) -> float or None.
    A 2px white edge keeps adjacent bars apart."""
    k = len(series)
    width = 0.8 / k
    for j, s in enumerate(series):
        xs, ys = [], []
        for i in range(len(groups)):
            v = value(i, j)
            if v is not None:
                xs.append(i - 0.4 + width * (j + 0.5))
                ys.append(v)
        bars = ax.bar(xs, ys, width, color=colors[j % len(colors)], label=s,
                      edgecolor="white", linewidth=2)
        if label_fmt:
            ax.bar_label(bars, labels=[label_fmt(y) for y in ys], padding=2, fontsize=7, color=INK_2)
    ax.set_xticks(range(len(groups)), groups, rotation=20, ha="right")
    ax.grid(axis="x", visible=False)


def save(fig, path: Path):
    fig.savefig(path)
    plt.close(fig)
    print(f"  {path}")


def per_machine_figures(rows, machine, out_dir):
    mine = [r for r in rows if r["machine"] == machine]
    cfgs = sorted({cfg_of(r) for r in mine}, key=config_rank)
    users = sorted({r["users"] for r in mine})
    by = {(cfg_of(r), r["users"]): r for r in mine}
    labels = [config_label(*c) for c in cfgs]
    ulabels = [f"{u} concurrent" for u in users]
    colors = SERIES if len(users) <= len(SERIES) else plt.cm.Blues_r([i / len(users) for i in range(len(users))])

    # Throughput. Only the peak bar of each configuration carries a number.
    peak = {c: max(by[(c, u)]["throughput_rps"] for u in users if (c, u) in by) for c in cfgs}
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(cfgs)), 3.8))
    grouped_bars(ax, labels, ulabels,
                 lambda i, j: by[(cfgs[i], users[j])]["throughput_rps"] if (cfgs[i], users[j]) in by else None,
                 colors)
    for i, c in enumerate(cfgs):
        ax.annotate(f"{peak[c]:.0f}", (i, peak[c]), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)
    ax.set_ylabel("requests / s")
    ax.set_title(f"Throughput on {machine}")
    ax.legend(ncols=len(users), loc="upper right")
    ax.margins(y=0.15)
    save(fig, out_dir / f"throughput_{machine}.png")

    # Latency: p50 bars, p95 as a short tick above each bar.
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(cfgs)), 3.8))
    grouped_bars(ax, labels, ulabels,
                 lambda i, j: by[(cfgs[i], users[j])]["latency_p50_ms"] if (cfgs[i], users[j]) in by else None,
                 colors)
    width = 0.8 / len(users)
    for i, c in enumerate(cfgs):
        for j, u in enumerate(users):
            if (c, u) in by:
                x = i - 0.4 + width * (j + 0.5)
                ax.hlines(by[(c, u)]["latency_p95_ms"], x - width * 0.35, x + width * 0.35, color=INK, linewidth=2)
    ax.plot([], [], color=INK, linewidth=2, label="p95")
    ax.set_ylabel("latency, ms (bars: p50)")
    ax.set_title(f"Latency on {machine}")
    if max(r["latency_p95_ms"] for r in mine) / max(1e-9, min(r["latency_p50_ms"] for r in mine)) > 50:
        ax.set_yscale("log")
    ax.legend(ncols=len(users) + 1, loc="upper left")
    save(fig, out_dir / f"latency_{machine}.png")

    # Smoothing vs N: two panels on their own axes (no dual axis).
    smooth = sorted({c[2] for c in cfgs if c[0] == "gaussian" and c[1] == "none"})
    if len(smooth) >= 3:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
        for j, u in enumerate(users):
            pts = [(n, by[(("gaussian", "none", n), u)]) for n in smooth if (("gaussian", "none", n), u) in by]
            if not pts:
                continue
            ns = [n for n, _ in pts]
            a1.plot(ns, [r["latency_p50_ms"] for _, r in pts], "-o", color=colors[j], lw=2, ms=5, label=ulabels[j])
            a2.plot(ns, [r["throughput_rps"] for _, r in pts], "-o", color=colors[j], lw=2, ms=5, label=ulabels[j])
        for a in (a1, a2):
            a.set_xscale("log")
            a.set_xticks(smooth, [str(n) for n in smooth])
            a.minorticks_off()
            a.set_xlabel("noise samples N")
        a1.set_yscale("log")
        a1.set_ylabel("p50 latency, ms")
        a1.set_title("Latency grows with N")
        a2.set_ylabel("requests / s")
        a2.set_title("Throughput falls with N")
        a2.legend()
        fig.suptitle(f"Randomized smoothing on {machine}", x=0.01, ha="left", fontweight="bold", color=INK)
        fig.tight_layout()
        save(fig, out_dir / f"smoothing_vs_n_{machine}.png")

    # CPU, when join_cpu columns are present.
    if any(str(r.get("cpu_util_vm", "")) not in ("", "None") for r in mine):
        def cpu(i, j):
            r = by.get((cfgs[i], users[j]))
            v = r.get("cpu_util_vm", "") if r else ""
            return float(v) * 100 if v not in ("", None) else None
        fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(cfgs)), 3.6))
        grouped_bars(ax, labels, ulabels, cpu, colors)
        ax.set_ylim(0, 125)
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel("API container CPU, % of VM")
        ax.set_title(f"CPU use on {machine}")
        ax.legend(ncols=len(users), loc="upper left")
        save(fig, out_dir / f"cpu_{machine}.png")


def cost_figure(peak, machines, prices, out_dir):
    table = prices["usd_per_hour"]
    priced = [m for m in machines if m in table]
    if not priced:
        print("  (no machine has a price in service/prices.json; skipping cost_per_1k.png)")
        return
    cfgs = sorted({c for (m, c) in peak if m in priced}, key=config_rank)

    def cost(i, j):
        r = peak.get((priced[j], cfgs[i]))
        return usd_per_1k(table[priced[j]], r["throughput_rps"]) if r and r["throughput_rps"] > 0 else None

    colors = SERIES if len(priced) <= len(SERIES) else plt.cm.Blues_r([i / len(priced) for i in range(len(priced))])
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(cfgs)), 3.8))
    grouped_bars(ax, [config_label(*c) for c in cfgs], priced, cost, colors)
    vals = [v for i in range(len(cfgs)) for j in range(len(priced)) if (v := cost(i, j))]
    if vals and max(vals) / min(vals) > 30:
        ax.set_yscale("log")
    ax.set_ylabel("USD per 1,000 requests")
    title = "Serving cost at peak throughput"
    if not prices.get("verified"):
        title += "  (prices NOT verified)"
    ax.set_title(title)
    ax.legend(ncols=len(priced), loc="upper left")
    save(fig, out_dir / "cost_per_1k.png")


def summary(rows, peak, prices, acc_rows, eps, out_dir):
    table = prices["usd_per_hour"]
    by = defaultdict(dict)
    for r in rows:
        by[(r["machine"], cfg_of(r))][r["users"]] = r
    out = []
    for (m, c) in sorted(peak, key=lambda k: (machine_sort_key(k[0]), config_rank(k[1]))):
        p = peak[(m, c)]
        one = by[(m, c)].get(1)
        price = table.get(m)
        out.append({
            "machine": m, "config": config_label(*c), "model": c[0], "defense": c[1], "n": c[2],
            "peak_rps": round(p["throughput_rps"], 1), "peak_at_users": p["users"],
            "p50_ms_1user": round(one["latency_p50_ms"], 1) if one else "",
            "p95_ms_1user": round(one["latency_p95_ms"], 1) if one else "",
            "p95_ms_at_peak": round(p["latency_p95_ms"], 1),
            "usd_per_1k": round(usd_per_1k(price, p["throughput_rps"]), 6) if price and p["throughput_rps"] > 0 else "",
            "clean_acc": accuracy(acc_rows, *c, 0) if acc_rows else None,
            f"robust_acc_eps{eps}": accuracy(acc_rows, *c, eps) if acc_rows else None,
        })
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    cols = list(out[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in out:
        lines.append("| " + " | ".join("" if r[c] is None else str(r[c]) for c in cols) + " |")
    note = "" if prices.get("verified") else "\n\nPrices in service/prices.json are **not verified** yet.\n"
    (out_dir / "summary.md").write_text(
        f"# Load test summary\n\nCost at each configuration's peak throughput; accuracy from results/accuracy.csv "
        f"(strongest attack at eps = {eps}/255).{note}\n" + "\n".join(lines) + "\n")
    print(f"  {out_dir / 'summary.csv'}\n  {out_dir / 'summary.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path, nargs="+", help="run_bench or join_cpu CSVs")
    ap.add_argument("--out-dir", type=Path, default=Path("results/figures/loadtest"))
    ap.add_argument("--accuracy", type=Path, default=Path("results/accuracy.csv"))
    ap.add_argument("--eps", type=int, default=2, help="eps (x/255) for the robust accuracy column")
    ap.add_argument("--prices", type=Path, default=None)
    args = ap.parse_args()

    rows = read_runs(args.csv)
    prices = load_prices(args.prices) if args.prices else load_prices()
    acc_rows = load_accuracy(args.accuracy)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    machines = sorted({r["machine"] for r in rows}, key=machine_sort_key)
    peak = peak_rows(rows)

    print(f"{len(rows)} runs on {', '.join(machines)}; writing to {args.out_dir}/")
    for m in machines:
        per_machine_figures(rows, m, args.out_dir)
    cost_figure(peak, machines, prices, args.out_dir)
    summary(rows, peak, prices, acc_rows, args.eps, args.out_dir)


if __name__ == "__main__":
    main()
