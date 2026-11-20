"""Lossless inference API (owner: C).

    POST /predict?model=baseline&defense=none&n=1     multipart field: file (PNG or .npy)
    GET  /health

Response of /predict:
    label          predicted class index
    probs          per-class probabilities (n == 1) or vote shares (n > 1)
    decode_ms      time to decode the upload
    preprocess_ms  time spent in the defense
    inference_ms   time spent in the model (or in randomized smoothing)

Run locally from the repo root:
    uvicorn service.app:app --port 8000
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from common import io as image_io
from service import stubs

log = logging.getLogger("service")

MAX_UPLOAD_BYTES = 1 << 20  # 1 MB; a 32x32 PNG is a few KB
MAX_N = 1000
SIGMA = 0.25

# Prefer the real modules from A and B; fall back to the stubs until they exist.
try:
    from models.load import load_model
    MODEL_SOURCE = "models.load"
except ImportError:
    load_model = stubs.load_model
    MODEL_SOURCE = "stub (random weights)"

try:
    from attacks_defenses.defenses import DEFENSES as _DEFENSES
    DEFENSE_SOURCE = "attacks_defenses.defenses"
except ImportError:
    _DEFENSES = stubs.DEFENSES
    DEFENSE_SOURCE = "stub (identity only)"

try:
    from attacks_defenses.smoothing import smoothed_predict
    SMOOTHING_SOURCE = "attacks_defenses.smoothing"
except ImportError:
    smoothed_predict = stubs.smoothed_predict
    SMOOTHING_SOURCE = "stub"

DEFENSES = {"none": lambda x: x, **_DEFENSES}
MODELS: dict[str, torch.nn.Module] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # One uvicorn worker per vCPU, one torch thread per worker,
    # so workers do not fight each other for the CPU.
    torch.set_num_threads(1)
    for name in stubs.MODEL_NAMES:
        try:
            MODELS[name] = load_model(name).eval()
        except Exception as exc:  # e.g. weights not uploaded yet
            log.warning("model %r not loaded: %s", name, exc)
    yield
    MODELS.clear()


app = FastAPI(title="adv-robust-cloud inference API", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": sorted(MODELS),
        "defenses": sorted(DEFENSES),
        "sources": {
            "models": MODEL_SOURCE,
            "defenses": DEFENSE_SOURCE,
            "smoothing": SMOOTHING_SOURCE,
        },
    }


# `async def` on purpose: inference runs on the event loop, so each worker
# handles one request at a time and the rest queue up. That keeps one worker
# on one core and makes the latency numbers easy to interpret.
@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model: str = Query("baseline"),
    defense: str = Query("none"),
    n: int = Query(1, ge=1, le=MAX_N, description="noise samples; n > 1 uses randomized smoothing"),
):
    if model not in MODELS:
        raise HTTPException(404, f"unknown model {model!r}; available: {sorted(MODELS)}")
    if defense not in DEFENSES:
        raise HTTPException(404, f"unknown defense {defense!r}; available: {sorted(DEFENSES)}")

    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "upload too large")

    t0 = time.perf_counter()
    try:
        x = image_io.decode(data)
    except ValueError as exc:
        raise HTTPException(415, str(exc))
    t1 = time.perf_counter()

    with torch.no_grad():
        x = DEFENSES[defense](x)
        t2 = time.perf_counter()

        net = MODELS[model]
        if n == 1:
            probs_t = torch.softmax(net(x), dim=1)[0]
            label, probs = int(probs_t.argmax()), probs_t.tolist()
        else:
            # TODO(team): confirm whether n > 1 should be restricted to model=gaussian
            # and whether it may be combined with an input-transformation defense.
            label, probs = smoothed_predict(net, x, n, SIGMA)
            if torch.is_tensor(label):  # B's batched version: labels [1], vote shares [1, C]
                label, probs = int(label[0]), probs[0]
            probs = [float(p) for p in probs]
        t3 = time.perf_counter()

    return {
        "label": label,
        "probs": probs,
        "model": model,
        "defense": defense,
        "n": n,
        "decode_ms": (t1 - t0) * 1e3,
        "preprocess_ms": (t2 - t1) * 1e3,
        "inference_ms": (t3 - t2) * 1e3,
    }
