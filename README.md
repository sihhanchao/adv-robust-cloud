# adv-robust-cloud

Adversarial robustness and defense overhead of a cloud-based image classification service
(Cloud & ML term project).

| Folder | Owner | Contents |
| --- | --- | --- |
| `models/` | A | model definition, training, white-box adversarial examples |
| `attacks_defenses/` | B | defenses, adaptive attacks, evaluation, black-box attack |
| `service/` | C | inference API, Docker, nginx rate limiting, load tests, cost analysis, demo |
| `common/` | all | `io.py`: image decoding and 8-bit quantization, shared by offline evaluation and the API |
| `results/` | all | CSV files and figures |

## Status of the service

The API runs end to end with placeholders (`service/stubs.py`): a randomly initialised
PreAct ResNet-18, an identity defense, and a simple randomized-smoothing predictor.
Predictions are meaningless until the real modules exist. `service/app.py` automatically
switches to `models/load.py`, `attacks_defenses/defenses.py` and
`attacks_defenses/smoothing.py` as soon as they are in the repo; `GET /health` shows
which ones are in use.

## Run the API locally (no Docker)

Requires Python 3.10+. Run everything from the repo root.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch                       # on Linux, add: --index-url https://download.pytorch.org/whl/cpu
pip install -r service/requirements.txt

python -m service.make_sample           # writes sample.png and sample.jpg
uvicorn service.app:app --port 8000
```

In a second terminal:

```bash
curl -s http://localhost:8000/health
curl -s -F "file=@sample.png" "http://localhost:8000/predict?model=baseline"
curl -s -F "file=@sample.png" "http://localhost:8000/predict?model=gaussian&n=10"   # randomized smoothing
curl -s -F "file=@sample.jpg" "http://localhost:8000/predict"                       # rejected: HTTP 415
```

A successful response contains `label`, `probs`, `decode_ms`, `preprocess_ms`, `inference_ms`.

## Run with Docker and nginx (rate limited)

```bash
docker compose -f service/docker-compose.yml up --build
```

The API is then served through nginx on port 8080:

```bash
curl -s http://localhost:8080/health
curl -s -F "file=@sample.png" "http://localhost:8080/predict?model=baseline"
```

Check the rate limit (10 requests/s, burst 20): send 60 requests at once and count the status codes.
Some of them should be `429`.

```bash
for i in $(seq 60); do
  curl -s -o /dev/null -w "%{http_code}\n" -F "file=@sample.png" "http://localhost:8080/predict" &
done | sort | uniq -c
```

Set the number of uvicorn workers with `WORKERS` (it should equal the number of vCPUs):

```bash
WORKERS=2 docker compose -f service/docker-compose.yml up --build
```

To build an image for GCP (x86) on an Apple Silicon Mac:

```bash
docker build --platform linux/amd64 -f service/Dockerfile -t adv-robust-api .
```

## API

`POST /predict?model=<name>&defense=<name>&n=<int>` with a multipart field `file` (PNG or `.npy`, 32x32 RGB).

| Parameter | Values | Default |
| --- | --- | --- |
| `model` | `baseline`, `gaussian`, `fast_at`, `robustbench` | `baseline` |
| `defense` | `none`, or a key of `DEFENSES` | `none` |
| `n` | number of noise samples; `n > 1` uses randomized smoothing (sigma = 0.25) | `1` |

JPEG uploads are rejected, because lossy compression would change the adversarial perturbation.
