"""Attacker vs defender cost, and what the rate limit does to the attacker (owner: C).

Joins the three parts of the project into the comparison the proposal feedback asks for:
  defender   serving cost per request and latency (C's load tests), training cost (A),
             clean and white-box robust accuracy (B)
  attacker   queries and dollars per successful black-box attack (B), time per success
             without a limit (B's measured query rate) and under the per-IP rate limit
             (C's measured 9.94 req/s), and with several IPs (experiment D)

    python -m loadtest.tradeoff

Inputs (defaults): results/loadtest_e2-2.csv, results/accuracy.csv, results/train_cost.csv,
results/blackbox_summary.csv, results/attacker_cost.csv, results/ratelimit_e2-2.csv.

Writes
  results/tradeoff.csv / .md                 one row per defense
  results/ratelimit_multi_ip.csv / .md       attack time vs number of attacker IPs
  results/figures/loadtest/attacker_vs_defender_cost.png
  results/figures/loadtest/attack_time_vs_ips.png

Time under the rate limit is a lower bound: it assumes the attacker always gets the full
per-IP rate, while a real client also loses time backing off after 429s. Extra IPs raise
the rate only up to what the server can process (its measured peak throughput).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from loadtest.common import accuracy, config_label, peak_rows, read_runs
from service.cost import load_prices, usd_per_1k

# Defenses in the table: the three black-box targets, then defenses without attack data.
CONFIGS = [("baseline", "none", 1), ("baseline", "jpeg50", 1), ("fast_at", "none", 1),
           ("robustbench", "none", 1), ("gaussian", "none", 10)]
IPS = [1, 2, 3, 4, 6, 8]


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [{k.strip(): (v or "").strip() for k, v in r.items()}
                for r in csv.DictReader(f, skipinitialspace=True)]


def target_cfg(target: str) -> tuple:
    model, defense = target.split(":")
    return (model, defense, 1)


def fmt(v, spec):
    return "" if v in (None, "") else format(v, spec)


def write_table(rows: list[dict], path: Path, title: str, note: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cols = list(rows[0])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join("" if r[c] is None else str(r[c]) for c in cols) + " |" for r in rows]
    path.with_suffix(".md").write_text(f"# {title}\n\n{note}\n\n" + "\n".join(md) + "\n")
    print(f"\n{title}\n" + "\n".join(md))
    print(f"wrote {path} and {path.with_suffix('.md')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--loadtest", type=Path, nargs="+", default=[Path("results/loadtest_e2-2.csv")])
    ap.add_argument("--machine", default="e2-standard-2")
    ap.add_argument("--accuracy", type=Path, default=Path("results/accuracy.csv"))
    ap.add_argument("--train-cost", type=Path, default=Path("results/train_cost.csv"))
    ap.add_argument("--blackbox", type=Path, default=Path("results/blackbox_summary.csv"))
    ap.add_argument("--attacker-cost", type=Path, default=Path("results/attacker_cost.csv"))
    ap.add_argument("--ratelimit", type=Path, default=Path("results/ratelimit_e2-2.csv"),
                    help="measured rate-limit run (experiment A); its throughput is the per-IP limit")
    ap.add_argument("--eps", type=int, default=2, help="eps (x/255) for the white-box robust accuracy column")
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--fig-dir", type=Path, default=Path("results/figures/loadtest"))
    args = ap.parse_args()

    prices = load_prices()
    price = prices["usd_per_hour"][args.machine]
    peak = peak_rows(read_runs(args.loadtest))
    runs = read_runs(args.loadtest)
    acc_rows = read_csv(args.accuracy)
    train = {r["model"]: float(r["usd"]) for r in read_csv(args.train_cost) if r.get("usd")}
    bb = {target_cfg(r["target"]): r for r in read_csv(args.blackbox) if r.get("mode", "api") == "api"}
    ac = {target_cfg(r["target"]): r for r in read_csv(args.attacker_cost)}
    rl = read_csv(args.ratelimit)
    limit_rps = max(float(r["throughput_rps"]) for r in rl) if rl else 10.0
    attack_price = float(next(iter(ac.values()))["usd_per_1k_requests"]) if ac else None
    attack_price_src = next(iter(ac.values()))["price_source"] if ac else ""

    # ---- one row per defense -------------------------------------------------------
    rows = []
    for cfg in CONFIGS:
        p = peak.get((args.machine, cfg))
        if p is None:
            continue
        one = next((r for r in runs if r["machine"] == args.machine and (r["model"], r["defense"], r["n"]) == cfg
                    and r["users"] == 1 and not r.get("label")), None)
        def_1k = usd_per_1k(price, p["throughput_rps"])
        row = {
            "defense": config_label(*cfg),
            "clean_acc": accuracy(acc_rows, *cfg, 0),
            f"whitebox_robust_acc_eps{args.eps}": accuracy(acc_rows, *cfg, args.eps),
            "train_usd": train.get(cfg[0], "") if cfg[0] != "robustbench" else 0.0,
            "p50_ms_1user": round(one["latency_p50_ms"], 1) if one else "",
            "capacity_rps": round(p["throughput_rps"], 1),
            "defender_usd_per_1k": round(def_1k, 6),
        }
        b, a = bb.get(cfg), ac.get(cfg)
        if a:
            q = float(a["queries_per_success"])
            unlimited_rps = float(b["total_queries"]) / float(b["wall_seconds"]) if b else None
            defender_per_success = q * def_1k / 1000
            row.update({
                "blackbox_robust_acc_eps8": float(b["robust_acc"]) if b else "",
                "queries_per_success": q,
                "attacker_usd_per_success": float(a["usd_per_success"]),
                "defender_usd_per_success": round(defender_per_success, 7),
                "cost_ratio_attacker_to_defender": round(float(a["usd_per_success"]) / defender_per_success),
                "attack_rps_unlimited": round(unlimited_rps, 1) if unlimited_rps else "",
                "sec_per_success_unlimited": round(q / unlimited_rps, 1) if unlimited_rps else "",
                "sec_per_success_rate_limited": round(q / min(limit_rps, unlimited_rps or limit_rps), 1),
            })
        rows.append(row)
    # same columns everywhere
    cols = list(dict.fromkeys(k for r in rows for k in r))
    rows = [{c: r.get(c, "") for c in cols} for r in rows]
    note = (f"Machine {args.machine} (${price}/h, prices verified: {prices.get('verified', False)}). "
            f"Defender cost per 1k at each defense's peak throughput. Attacker pays "
            f"${attack_price}/1k requests ({attack_price_src}). Black-box attack: Square, eps 8/255, "
            f"<=1000 queries/image, 100 images (B). Rate limit measured at {limit_rps} req/s per IP; "
            "time under the limit is a lower bound (back-off after 429s is not counted). "
            "robustbench is a public pretrained model, so its training cost to us is 0. "
            "Smoothing was not attacked (its outputs are random).")
    write_table(rows, args.out_dir / "tradeoff.csv", "Attacker vs defender cost per defense", note)

    # ---- experiment D: attack time vs number of attacker IPs ------------------------
    multi = []
    for cfg in CONFIGS:
        a, b, p = ac.get(cfg), bb.get(cfg), peak.get((args.machine, cfg))
        if not (a and b and p):
            continue
        q = float(a["queries_per_success"])
        per_ip = min(limit_rps, float(b["total_queries"]) / float(b["wall_seconds"]))
        cap = p["throughput_rps"]
        for k in IPS:
            rate = min(k * per_ip, cap)
            multi.append({"defense": config_label(*cfg), "ips": k, "attack_rps": round(rate, 2),
                          "capped_by_server": k * per_ip > cap,
                          "queries_per_success": q, "sec_per_success": round(q / rate, 1),
                          "successes_per_hour": round(3600 * rate / q, 1)})
    if multi:
        write_table(multi, args.out_dir / "ratelimit_multi_ip.csv",
                    "Experiment D: attack time vs number of attacker IPs",
                    f"Each IP is held to {limit_rps} req/s; the total cannot exceed the server's measured "
                    f"peak throughput on {args.machine}, at which point the attack also slows normal users "
                    "down (experiment C). Lower bound on time: back-off after 429s is not counted.")

    plot(rows, multi, args, attack_price)


def plot(rows, multi, args, attack_price):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from loadtest.plot_results import INK, INK_2, SERIES

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    attacked = [r for r in rows if r.get("attacker_usd_per_success") not in ("", None)]
    if attacked:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        names = [r["defense"] for r in attacked]
        xs = range(len(attacked))
        w = 0.38
        att = [r["attacker_usd_per_success"] for r in attacked]
        dfn = [r["defender_usd_per_success"] for r in attacked]
        b1 = ax.bar([x - w / 2 for x in xs], att, w, color=SERIES[1], edgecolor="white", linewidth=2,
                    label=f"attacker pays (${attack_price}/1k requests)")
        b2 = ax.bar([x + w / 2 for x in xs], dfn, w, color=SERIES[0], edgecolor="white", linewidth=2,
                    label="defender's cost to serve those requests")
        ax.bar_label(b1, labels=[f"${v:.2f}" for v in att], padding=2, fontsize=8, color=INK)
        ax.bar_label(b2, labels=[f"${v:.2g}" for v in dfn], padding=2, fontsize=8, color=INK)
        ax.set_yscale("log")
        ax.set_xticks(list(xs), names)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("USD per successful attack")
        ax.set_title("Cost of one successful black-box attack")
        ax.legend(loc="upper left")
        ax.margins(y=0.3)
        path = args.fig_dir / "attacker_vs_defender_cost.png"
        fig.savefig(path)
        plt.close(fig)
        print(f"wrote {path}")

    if multi:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for j, name in enumerate(dict.fromkeys(m["defense"] for m in multi)):
            pts = [m for m in multi if m["defense"] == name]
            ax.plot([m["ips"] for m in pts], [m["sec_per_success"] for m in pts], "-o", lw=2, ms=6,
                    color=SERIES[j % len(SERIES)], label=name)
            capped = [m for m in pts if m["capped_by_server"]]
            if capped:
                ax.plot([m["ips"] for m in capped], [m["sec_per_success"] for m in capped], "o", ms=10,
                        mfc="white", mec=SERIES[j % len(SERIES)], mew=2)
        ax.plot([], [], "o", ms=10, mfc="white", mec=INK_2, mew=2, label="server at capacity")
        ax.set_yscale("log")
        ax.set_xticks(IPS)
        ax.set_xlabel("attacker IPs (each held to the per-IP limit)")
        ax.set_ylabel("seconds per successful attack")
        ax.set_title("More IPs get around the per-IP limit")
        ax.legend()
        path = args.fig_dir / "attack_time_vs_ips.png"
        fig.savefig(path)
        plt.close(fig)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
