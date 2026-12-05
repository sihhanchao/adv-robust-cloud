"""Table and figure for rate-limit experiment C (owner: C).

Does the per-IP rate limit protect normal users from one flooding client?

    python -m loadtest.exp_c_report --legit results/expc_legit.csv --attacker results/expc_attacker.csv

Writes results/ratelimit_expc.csv / .md and results/figures/loadtest/ratelimit_expc.png:
normal users' latency and throughput with no attacker, with an attacker held to a per-IP
limit of 2 or 10 req/s, and with an attacker on the whitelist (no limit), for baseline and
smoothing N = 10. Scenarios without data are skipped.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

SCENARIOS = [("none", "no attacker"), ("limited2", "attacker, limit 2 req/s"),
             ("limited", "attacker, limit 10 req/s"), ("unlimited", "attacker, no limit")]
CONFIGS = [(("baseline", "none", "1"), "baseline"), (("gaussian", "none", "10"), "smoothing N=10")]


def latest(path: Path) -> dict:
    rows = {}
    if path and path.exists():
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                rows[(r["label"], r["model"], r["defense"], r["n"])] = r  # later rows win
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legit", type=Path, default=Path("results/expc_legit.csv"))
    ap.add_argument("--attacker", type=Path, default=Path("results/expc_attacker.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/ratelimit_expc.csv"))
    ap.add_argument("--fig-dir", type=Path, default=Path("results/figures/loadtest"))
    args = ap.parse_args()

    legit, attacker = latest(args.legit), latest(args.attacker)
    out = []
    for cfg, cname in CONFIGS:
        for scen, sname in SCENARIOS:
            lg = legit.get((f"legit_{scen}", *cfg))
            at = attacker.get((f"attacker_{scen}", *cfg))
            if not lg:
                continue
            out.append({
                "config": cname, "scenario": sname,
                "legit_rps": lg["throughput_rps"], "legit_p50_ms": lg["latency_p50_ms"],
                "legit_p95_ms": lg["latency_p95_ms"], "legit_errors": lg["errors"],
                "attacker_ok_rps": at["throughput_rps"] if at else "",
                "attacker_429": at["http_429"] if at else "",
            })
    if not out:
        raise SystemExit(f"no rows in {args.legit}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    cols = list(out[0])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in out]
    args.out.with_suffix(".md").write_text(
        "# Rate-limit experiment C: does the limit protect normal users?\n\n"
        "4 normal users at ~20% of the VM's capacity; one attacker with 8 closed-loop users; "
        "nginx limit per IP with burst 20; normal users are on the whitelist.\n\n" + "\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {args.out} and {args.out.with_suffix('.md')}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from loadtest.plot_results import INK, SERIES  # shared style

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (cfg, cname) in zip(axes, CONFIGS):
        rows = [r for r in out if r["config"] == cname]
        names = [r["scenario"].replace(", ", ",\n") for r in rows]
        p50 = [float(r["legit_p50_ms"]) for r in rows]
        p95 = [float(r["legit_p95_ms"]) for r in rows]
        xs = range(len(rows))
        ax.bar(xs, p50, 0.55, color=SERIES[0], edgecolor="white", linewidth=2)
        ax.hlines(p95, [x - 0.2 for x in xs], [x + 0.2 for x in xs], color=INK, linewidth=2)
        for x, v, top in zip(xs, p50, p95):
            ax.annotate(f"{v:,.0f} ms", (x, max(v, top)), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=8, color=INK)
        ax.set_xticks(list(xs), names)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.15)
        ax.set_title(cname)
        ax.set_ylabel("normal users' latency, ms")
    fig.legend(handles=[plt.Line2D([], [], color=INK, lw=2)], labels=["p95 (bars: p50)"],
               loc="upper right", frameon=False)
    fig.suptitle("Does the per-IP rate limit protect normal users?", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    path = args.fig_dir / "ratelimit_expc.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
