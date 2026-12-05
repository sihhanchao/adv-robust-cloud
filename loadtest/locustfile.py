"""Closed-loop load test for POST /predict (owner: C).

Every simulated user sends one request, waits for the answer, and sends the next
one right away (no think time). So the number of users is the concurrency level.

Settings come from environment variables, which loadtest/run_bench.py sets:
    LT_MODEL     model name            (default baseline)
    LT_DEFENSE   defense name          (default none)
    LT_N         noise samples         (default 1)
    LT_IMAGES    folder of PNG files   (default loadtest/images)
    LT_LOG       per-request CSV log   (optional; written when the run stops)
    LT_RATE      requests/s per user   (optional; default 0 = no think time, closed loop)

Run by hand, for a quick look:
    LT_MODEL=baseline locust -f loadtest/locustfile.py --headless \
        -u 8 -r 8 -t 60s --host http://localhost:8000
"""
from __future__ import annotations

import csv
import json
import os
import random
import time
from pathlib import Path

import gevent
from locust import HttpUser, constant, constant_throughput, events, task

MODEL = os.environ.get("LT_MODEL", "baseline")
DEFENSE = os.environ.get("LT_DEFENSE", "none")
N = int(os.environ.get("LT_N", "1"))
IMAGE_DIR = Path(os.environ.get("LT_IMAGES", Path(__file__).parent / "images"))
LOG_PATH = os.environ.get("LT_LOG")
RATE = float(os.environ.get("LT_RATE", "0"))

IMAGES = [p.read_bytes() for p in sorted(IMAGE_DIR.glob("*.png"))]
if not IMAGES:
    raise SystemExit(f"no PNG files in {IMAGE_DIR}; run python -m loadtest.make_images first")

# One row per request: end time, client latency, HTTP status, server-side timings.
ROWS: list[tuple] = []


class PredictUser(HttpUser):
    # LT_RATE > 0 models normal users who send at a steady pace (each user aims for
    # RATE requests/s and never faster); 0 sends the next request right away.
    wait_time = constant_throughput(RATE) if RATE > 0 else constant(0)

    def on_start(self):
        # Users start at the same moment; without a random offset, steady-pace users
        # stay in step and their requests always arrive together.
        if RATE > 0:
            gevent.sleep(random.uniform(0, 1 / RATE))
            # constant_throughput measures from when the user was created, so it would
            # subtract this sleep from the next wait and pull the users back into step.
            # Restart its clock from now to keep the random offset.
            self._cp_last_run = time.perf_counter()

    @task
    def predict(self):
        url = f"/predict?model={MODEL}&defense={DEFENSE}&n={N}"
        files = {"file": ("x.png", random.choice(IMAGES), "image/png")}
        start = time.perf_counter()
        with self.client.post(url, files=files, name="/predict", catch_response=True) as resp:
            latency_ms = (time.perf_counter() - start) * 1e3
            server = {}
            if resp.status_code == 200:
                try:
                    server = resp.json()
                    resp.success()
                except (json.JSONDecodeError, ValueError):
                    resp.failure("response is not JSON")
            else:
                resp.failure(f"HTTP {resp.status_code}")
            ROWS.append((
                time.time(),
                round(latency_ms, 3),
                resp.status_code,
                round(server.get("decode_ms", float("nan")), 3),
                round(server.get("preprocess_ms", float("nan")), 3),
                round(server.get("inference_ms", float("nan")), 3),
            ))


@events.quitting.add_listener
def _write_log(environment, **_):
    if not LOG_PATH:
        return
    Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_end", "latency_ms", "status", "decode_ms", "preprocess_ms", "inference_ms"])
        w.writerows(ROWS)
