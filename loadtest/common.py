"""Helpers shared by the Part C analysis scripts (owner: C).

Reading run_bench CSVs, naming configurations, and looking up accuracy and cost.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

from loadtest.run_bench import DEFENSES

MODEL_ORDER = ["baseline", "fast_at", "robustbench", "gaussian"]
KEY = ("machine", "model", "defense", "n", "users", "label")


def config_label(model: str, defense: str, n: int) -> str:
    """Short name used in figures, e.g. 'baseline + jpeg50' or 'smoothing N=10'."""
    if model == "gaussian" and defense == "none":
        return f"smoothing N={n}"
    name = model if defense == "none" else f"{model} + {defense}"
    return name if n == 1 else f"{name}, N={n}"


def config_rank(cfg: tuple) -> tuple:
    """Order used in every table and figure: baseline and its defenses, fast_at,
    robustbench, then smoothing by increasing N."""
    model, defense, n = cfg
    m = MODEL_ORDER.index(model) if model in MODEL_ORDER else len(MODEL_ORDER)
    d = DEFENSES.index(defense) if defense in DEFENSES else len(DEFENSES)
    return (m, d, n, model, defense)


def machine_vcpus(machine: str) -> int | None:
    """e2-standard-4 -> 4, e2-small -> 2; None if unknown (e.g. 'local')."""
    m = re.search(r"-(\d+)$", machine)
    if m:
        return int(m.group(1))
    return {"e2-micro": 2, "e2-small": 2, "e2-medium": 2}.get(machine)


def read_runs(paths: list[Path]) -> list[dict]:
    """Rows from run_bench CSVs. If a setting was run more than once, the latest row wins."""
    latest: dict[tuple, dict] = {}
    for path in paths:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                r["n"], r["users"] = int(r["n"]), int(r["users"])
                for col in ("throughput_rps", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
                            "latency_mean_ms", "server_inference_ms", "window_start", "window_end"):
                    if r.get(col) not in (None, ""):
                        r[col] = float(r[col])
                key = tuple(r.get(k, "") for k in KEY)
                if key not in latest or r["timestamp"] >= latest[key]["timestamp"]:
                    latest[key] = r
    rows = list(latest.values())
    if not rows:
        raise SystemExit("no rows in " + ", ".join(map(str, paths)))
    return rows


def cfg_of(r: dict) -> tuple:
    return (r["model"], r["defense"], r["n"])


def peak_rows(rows: list[dict]) -> dict[tuple, dict]:
    """For each (machine, config), the run with the highest throughput (the VM's capacity)."""
    peak: dict[tuple, dict] = {}
    for r in rows:
        k = (r["machine"], cfg_of(r))
        if k not in peak or r["throughput_rps"] > peak[k]["throughput_rps"]:
            peak[k] = r
    return peak


def load_accuracy(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def accuracy(acc_rows: list[dict], model: str, defense: str, n: int, eps: int) -> float | None:
    """Accuracy from results/accuracy.csv (Part B) for a served configuration.

    eps = 0 gives clean accuracy; otherwise the strongest attack recorded at that eps
    (lowest accuracy), the same rule as attacks_defenses/plot_results.py.
    Smoothing (gaussian, no defense) uses the 'smoothing' experiment with n_rs = n.
    """
    if model == "gaussian" and defense == "none":
        cand = [r for r in acc_rows if r["exp"] == "smoothing" and r["n_rs"] == str(n)]
    elif n == 1:
        cand = [r for r in acc_rows if r["exp"] == "transforms" and r["model"] == model
                and r["defense"] == defense]
    else:
        return None
    if eps == 0:
        accs = [float(r["acc"]) for r in cand if r["attack"] == "clean"]
    else:
        accs = [float(r["acc"]) for r in cand if r["attack"] != "clean" and int(r["eps"]) == eps]
    return min(accs) if accs else None
