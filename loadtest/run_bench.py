"""Run a set of load tests against the API and write one CSV row per run (owner: C).

Each run is one (model, defense, n, users) setting. It runs Locust for --duration
seconds, drops the first --warmup seconds (cold caches, workers starting up), and
measures the steady state that is left.

The output CSV has the `machine` and `throughput_rps` columns that service/cost.py
needs, so the cost per 1,000 requests is one more command:

    python -m loadtest.run_bench --host http://10.142.0.10:8080 \
        --machine e2-standard-2 --preset core --out results/loadtest_e2-2.csv
    python -m service.cost --csv results/loadtest_e2-2.csv

Presets (from results/partb_results.md, "For the system and cost analysis"):
    quick      baseline only, short runs: checks that everything works
    core       baseline, baseline + jpeg50, fast_at, smoothing N = 1 and 10
    defenses   baseline with each of the 7 defenses
    smoothing  gaussian model, N = 1, 5, 10, 25, 50, 100
    models     each of the 4 models, no defense
    all        everything above (duplicates removed)

Instead of a preset, --configs runs exactly the settings given (model:defense:n).
--rate sets a steady request rate per user (normal users); --label tags every row
(e.g. the rate-limit scenario), so runs of the same setting can be told apart.

Use --dry-run to see the plan and how long it will take.
Per-request logs go to results/raw/loadtest/ (ignored by git).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCUSTFILE = HERE / "locustfile.py"

DEFENSES = ["none", "jpeg75", "jpeg50", "bit5", "bit4", "gauss3", "gauss5"]
PRESETS = {
    "quick": [("baseline", "none", 1)],
    "core": [
        ("baseline", "none", 1),
        ("baseline", "jpeg50", 1),
        ("fast_at", "none", 1),
        ("gaussian", "none", 1),
        ("gaussian", "none", 10),
    ],
    "defenses": [("baseline", d, 1) for d in DEFENSES],
    "smoothing": [("gaussian", "none", n) for n in (1, 5, 10, 25, 50, 100)],
    "models": [(m, "none", 1) for m in ("baseline", "fast_at", "gaussian", "robustbench")],
}
PRESETS["all"] = list(dict.fromkeys(c for name in ("core", "defenses", "smoothing", "models") for c in PRESETS[name]))

COLUMNS = [
    "timestamp", "machine", "workers", "host", "model", "defense", "n", "users",
    "duration_s", "warmup_s", "window_s", "requests", "ok", "errors", "http_429",
    "throughput_rps", "latency_mean_ms", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
    "server_decode_ms", "server_preprocess_ms", "server_inference_ms",
    "window_start", "window_end", "raw_log", "label", "rate_per_user",
]


def percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not sorted_vals:
        return math.nan
    k = (len(sorted_vals) - 1) * q / 100
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def mean(vals: list[float]) -> float:
    vals = [v for v in vals if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else math.nan


def summarize(log_path: Path, duration: float, warmup: float) -> dict:
    """Steady-state numbers from one per-request log."""
    with open(log_path) as f:
        rows = [
            {k: float(v) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]
    if not rows:
        raise RuntimeError(f"{log_path} is empty: no request finished")

    # The run starts when the first request was sent.
    t0 = min(r["t_end"] - r["latency_ms"] / 1e3 for r in rows)
    start, end = t0 + warmup, t0 + duration
    window = [r for r in rows if start <= r["t_end"] <= end]
    ok = [r for r in window if r["status"] == 200]
    lat = sorted(r["latency_ms"] for r in ok)
    span = end - start
    return {
        "window_s": round(span, 1),
        "requests": len(window),
        "ok": len(ok),
        "errors": len(window) - len(ok),
        "http_429": sum(r["status"] == 429 for r in window),
        "throughput_rps": round(len(ok) / span, 3),
        "latency_mean_ms": round(mean(lat), 2),
        "latency_p50_ms": round(percentile(lat, 50), 2),
        "latency_p95_ms": round(percentile(lat, 95), 2),
        "latency_p99_ms": round(percentile(lat, 99), 2),
        "server_decode_ms": round(mean([r["decode_ms"] for r in ok]), 3),
        "server_preprocess_ms": round(mean([r["preprocess_ms"] for r in ok]), 3),
        "server_inference_ms": round(mean([r["inference_ms"] for r in ok]), 3),
        "window_start": round(start, 3),
        "window_end": round(end, 3),
    }


def check_health(host: str, configs) -> None:
    with urllib.request.urlopen(f"{host}/health", timeout=10) as resp:
        health = json.load(resp)
    missing = {m for m, _, _ in configs} - set(health["models"])
    missing |= {d for _, d, _ in configs} - set(health["defenses"])
    if missing:
        raise SystemExit(f"API at {host} does not serve: {sorted(missing)}")
    print(f"health ok: {health['models']}  sources={health.get('sources')}")


def run_one(args, model, defense, n, users, raw_dir: Path) -> dict:
    label = f"{args.label}_" if args.label else ""
    tag = f"{args.machine}_{label}{model}_{defense}_n{n}_u{users}_{int(time.time())}"
    log_path = raw_dir / f"{tag}.csv"
    env = {
        **os.environ,
        "LT_MODEL": model, "LT_DEFENSE": defense, "LT_N": str(n),
        "LT_IMAGES": str(args.images), "LT_LOG": str(log_path),
        "LT_RATE": str(args.rate),
    }
    cmd = [
        sys.executable, "-m", "locust", "-f", str(LOCUSTFILE), "--headless",
        "-u", str(users), "-r", str(users), "-t", f"{args.duration}s",
        "--host", args.host, "--only-summary", "--stop-timeout", "30",
        "--loglevel", "WARNING",
    ]
    # Locust exits with 1 when any request failed (e.g. a 429); that is data, not a crash.
    locust_out = raw_dir / f"{tag}.locust.txt"
    with open(locust_out, "w") as out:
        subprocess.run(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, check=False)
    if not log_path.exists():
        tail = "".join(locust_out.read_text().splitlines(keepends=True)[-8:])
        raise SystemExit(f"\nLocust failed for {tag}. Last lines of {locust_out}:\n{tail}")
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": args.machine, "workers": args.workers, "host": args.host,
        "model": model, "defense": defense, "n": n, "users": users,
        "duration_s": args.duration, "warmup_s": args.warmup,
        **summarize(log_path, args.duration, args.warmup),
        "raw_log": str(log_path),
        "label": args.label, "rate_per_user": args.rate,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", required=True, help="e.g. http://10.142.0.10:8080 (use the internal IP from the loadgen VM)")
    ap.add_argument("--machine", required=True, help="machine type of the API VM, e.g. e2-standard-2 (a key in service/prices.json)")
    ap.add_argument("--workers", type=int, default=None, help="uvicorn workers on the API VM, recorded in the CSV")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="core")
    ap.add_argument("--configs", nargs="+", default=None, metavar="MODEL:DEFENSE:N",
                    help="run exactly these settings instead of a preset")
    ap.add_argument("--rate", type=float, default=0.0,
                    help="requests/s per user (default 0: closed loop, no think time)")
    ap.add_argument("--label", default="", help="tag stored in the CSV, e.g. the scenario name")
    ap.add_argument("--users", type=int, nargs="+", default=None, help="concurrency levels (default 1 8 32; quick: 1 8)")
    ap.add_argument("--duration", type=int, default=None, help="seconds per run (default 180; quick: 40)")
    ap.add_argument("--warmup", type=int, default=None, help="seconds dropped at the start (default 30; quick: 10)")
    ap.add_argument("--pause", type=int, default=5, help="seconds between runs so the queue drains")
    ap.add_argument("--images", type=Path, default=HERE / "images")
    ap.add_argument("--out", type=Path, default=Path("results/loadtest.csv"))
    ap.add_argument("--raw-dir", type=Path, default=Path("results/raw/loadtest"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    quick = args.preset == "quick"
    args.users = args.users or ([1, 8] if quick else [1, 8, 32])
    args.duration = args.duration or (40 if quick else 180)
    args.warmup = args.warmup if args.warmup is not None else (10 if quick else 30)
    if args.warmup >= args.duration:
        raise SystemExit("--warmup must be shorter than --duration")
    args.host = args.host.rstrip("/")

    if args.configs:
        try:
            configs = [(m, d, int(n)) for m, d, n in (c.split(":") for c in args.configs)]
        except ValueError:
            raise SystemExit("--configs entries look like baseline:none:1 or gaussian:none:10")
    else:
        configs = PRESETS[args.preset]
    runs = [(m, d, n, u) for (m, d, n) in configs for u in args.users]
    minutes = len(runs) * (args.duration + args.pause) / 60
    print(f"{len(runs)} runs x {args.duration}s  ->  about {minutes:.0f} minutes")
    if args.dry_run:
        for r in runs:
            print("  model=%s defense=%s n=%d users=%d" % r)
        return

    check_health(args.host, configs)
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.out.exists()

    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            w.writeheader()
        for i, (m, d, n, u) in enumerate(runs, 1):
            print(f"[{i}/{len(runs)}] model={m} defense={d} n={n} users={u} ...", end=" ", flush=True)
            row = run_one(args, m, d, n, u, args.raw_dir)
            w.writerow(row)
            f.flush()  # keep finished runs even if a later one crashes
            print(f"{row['throughput_rps']} rps, p50 {row['latency_p50_ms']} ms, "
                  f"p95 {row['latency_p95_ms']} ms, errors {row['errors']} (429: {row['http_429']})")
            if row["http_429"] and not args.label:
                print("   ! got 429s: the load generator's IP is not on the nginx whitelist")
            time.sleep(args.pause)
    print(f"wrote {len(runs)} rows to {args.out}")


if __name__ == "__main__":
    main()
