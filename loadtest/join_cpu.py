"""Add CPU and memory use to load-test results (owner: C).

loadtest/monitor.sh logs `docker stats` on the API VM every 5 seconds. Each row of
a run_bench CSV has the steady-state window (window_start, window_end). This script
averages the monitor samples that fall inside each window.

    # on the API VM, during the benchmark
    sh monitor.sh > stats_e2-2.csv
    # copy it back, then
    python -m loadtest.join_cpu --bench results/loadtest_e2-2.csv --stats results/raw/stats_e2-2.csv

Added columns (for the container given by --container, default api):
    cpu_samples       monitor samples inside the window (0 = no overlap, check the clocks)
    cpu_mean_pct      mean docker CPU %, where 100 = one full vCPU
    cpu_max_pct       highest sample
    cpu_util_vm       cpu_mean_pct / (vCPUs * 100): share of the whole VM, 0..1
    mem_mib_mean      mean memory in MiB
    nginx_cpu_mean_pct  the same mean for the nginx container (gateway overhead)

Both VMs sync their clocks with Google's NTP, so the timestamps line up.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from loadtest.common import machine_vcpus

UNITS = {"b": 1 / 2**20, "kib": 1 / 1024, "kb": 1 / 1024, "mib": 1, "mb": 1,
         "gib": 1024, "gb": 1024}


def parse_mib(text: str) -> float:
    """'512.3MiB / 7.75GiB' -> 512.3 (the used part, in MiB)."""
    m = re.match(r"\s*([\d.]+)\s*([A-Za-z]+)", text)
    if not m:
        return float("nan")
    return float(m.group(1)) * UNITS.get(m.group(2).lower(), float("nan"))


def read_stats(path: Path) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                rows.append({"t": float(r["t"]), "container": r["container"].strip(),
                             "cpu": float(r["cpu_percent"]), "mem": parse_mib(r["mem_usage"])})
            except (KeyError, ValueError):
                continue  # a half-written last line when monitor.sh was stopped
    if not rows:
        raise SystemExit(f"no samples in {path}; is it the output of loadtest/monitor.sh?")
    return rows


def mean(vals):
    vals = [v for v in vals if v == v]  # drop NaN
    return sum(vals) / len(vals) if vals else ""


def join(bench: list[dict], stats: list[dict], container: str, vcpus_override: int | None) -> int:
    missing = 0
    for r in bench:
        lo, hi = float(r["window_start"]), float(r["window_end"])
        inside = [s for s in stats if lo <= s["t"] <= hi]
        api = [s for s in inside if s["container"] == container]
        ngx = [s for s in inside if s["container"] == "nginx"]
        vcpus = vcpus_override or machine_vcpus(r["machine"])
        cpu = mean([s["cpu"] for s in api])
        r["cpu_samples"] = len(api)
        r["cpu_mean_pct"] = round(cpu, 1) if cpu != "" else ""
        r["cpu_max_pct"] = round(max(s["cpu"] for s in api), 1) if api else ""
        r["cpu_util_vm"] = round(cpu / (vcpus * 100), 3) if cpu != "" and vcpus else ""
        mem = mean([s["mem"] for s in api])
        r["mem_mib_mean"] = round(mem, 1) if mem != "" else ""
        ngx_cpu = mean([s["cpu"] for s in ngx])
        r["nginx_cpu_mean_pct"] = round(ngx_cpu, 1) if ngx_cpu != "" else ""
        missing += not api
    return missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, required=True, help="CSV written by loadtest.run_bench")
    ap.add_argument("--stats", type=Path, required=True, help="CSV written by loadtest/monitor.sh")
    ap.add_argument("--container", default="api")
    ap.add_argument("--vcpus", type=int, default=None, help="override the vCPU count taken from the machine name")
    ap.add_argument("--out", type=Path, default=None, help="default: <bench>_cpu.csv")
    args = ap.parse_args()

    with open(args.bench, newline="") as f:
        bench = list(csv.DictReader(f))
    stats = read_stats(args.stats)
    missing = join(bench, stats, args.container, args.vcpus)

    out = args.out or args.bench.with_name(args.bench.stem + "_cpu.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bench[0].keys()))
        w.writeheader()
        w.writerows(bench)
    print(f"wrote {len(bench)} rows to {out}")
    for r in bench:
        print(f"  {r['model']:>11} {r['defense']:>7} n={r['n']:<3} users={r['users']:<3} "
              f"{r['throughput_rps']:>8} rps  cpu {r['cpu_mean_pct']}%  (VM {r['cpu_util_vm']})")
    if missing:
        print(f"WARNING: {missing} runs have no monitor samples in their window; "
              "check that monitor.sh ran during the benchmark and that --container is right")


if __name__ == "__main__":
    main()
