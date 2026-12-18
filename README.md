# adv-robust-cloud

Adversarial robustness and defense overhead of a cloud-based image classification service.
Term project for Cloud and Machine Learning (CSCI-GA.3033-085), NYU, Fall 2026.

We train CIFAR-10 classifiers (Part A), evaluate input-transform defenses, randomized smoothing and
adaptive / black-box attacks (Part B), and deploy everything as one API on GCP Compute Engine to
measure what each defense costs to serve and what an attacker pays to break it (Part C).

## Main results

| Question | Answer |
| --- | --- |
| Which defenses resist adaptive attacks? | Only adversarial training and randomized smoothing. Every input transform falls to 0–8% accuracy at ε = 8/255 under adaptive (BPDA) attack. |
| What does robustness cost to serve? | Robust models serve at the same speed as the baseline (~38 req/s on e2-standard-2, USD 0.48 per 1M requests). Randomized smoothing with N = 10 costs 8.6× more (USD 4.17 per 1M). |
| Training vs serving cost | At similar robustness (ε = 2/255), fast adversarial training pays for its extra training cost after ~38,000 requests compared with smoothing (37,000–42,000 over three repeated runs). |
| What does an attacker pay? | A Square black-box attack through the API costs USD 0.31 per success against the baseline and USD 4.59 against fast_at (priced at Google Cloud Vision rates). |
| Do rate limits help? | A 10 req/s per-IP limit slows a single attacker ≥ 2.6× and protects normal users of a cheap model, but never triggers for smoothing, whose capacity (4.5 req/s) is below the limit. |

Detailed numbers are in `results/` (see [Reproducing the results](#reproducing-the-results)).

## Repository layout

| Folder | Owner | Contents |
| --- | --- | --- |
| `models/` | A (Yingqi Bian) | PreAct ResNet-18, training (`train.py`, `config.json`), `load.py` used by B and C |
| `attacks_defenses/` | B (Yiran Jiao) | input transforms, randomized smoothing, PGD / BPDA / EOT-PGD, Square black-box attack, attacker cost, demo images. See [`attacks_defenses/README.md`](attacks_defenses/README.md) |
| `service/` | C (Sih-Han Chao) | FastAPI inference API, Dockerfile, docker-compose, nginx rate limiting, cost model and GCP prices |
| `loadtest/` | C | Locust load tests, CPU monitoring, break-even, attacker-vs-defender cost, rate-limit experiments |
| `common/` | all | `io.py` (lossless image decoding and 8-bit quantization, shared by offline evaluation and the API), `attack_config.py` (test subset and attack settings) |
| `tests/` | all | smoke tests (`test_partb.py`, `test_cost.py`) |
| `results/` | all | CSV / Markdown results and figures used in the report |

## Model weights

Weights are not stored in git. Download `baseline.pt`, `gaussian.pt` and `fast_at.pt` from the Kaggle
dataset [`derekbian/adv-weight`](https://www.kaggle.com/datasets/derekbian/adv-weight) into
`checkpoints/` at the repo root. The RobustBench model (`Sehwag2021Proxy_R18`) is downloaded
automatically on first use.

```
checkpoints/
├── baseline.pt
├── gaussian.pt
└── fast_at.pt
```

## Run the API locally (no Docker)

Requires Python 3.10+. Run everything from the repo root.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision           # on Linux, add: --index-url https://download.pytorch.org/whl/cpu
pip install -r service/requirements.txt
pip install git+https://github.com/RobustBench/robustbench.git

python -m service.make_sample           # writes sample.png and sample.jpg
uvicorn service.app:app --port 8000
```

In a second terminal:

```bash
curl -s http://localhost:8000/health
curl -s -F "file=@sample.png" "http://localhost:8000/predict?model=baseline"
curl -s -F "file=@sample.png" "http://localhost:8000/predict?model=baseline&defense=jpeg50"
curl -s -F "file=@sample.png" "http://localhost:8000/predict?model=gaussian&n=10"   # randomized smoothing
curl -s -F "file=@sample.jpg" "http://localhost:8000/predict"                       # rejected: HTTP 415
```

If a model's weights are missing, the API still starts without that model and logs a warning;
`GET /health` lists the models that are loaded.

## Run with Docker and nginx (rate limited)

The image includes the weights, so download them into `checkpoints/` first.

```bash
docker compose -f service/docker-compose.yml up --build
```

The API is then served through nginx on port 8080. nginx limits each client IP to 10 requests/s
(burst 20) and answers `429` beyond that:

```bash
for i in $(seq 60); do
  curl -s -o /dev/null -w "%{http_code}\n" -F "file=@sample.png" "http://localhost:8080/predict" &
done | sort | uniq -c
```

Set the number of uvicorn workers with `WORKERS` (it should equal the number of vCPUs):

```bash
WORKERS=2 docker compose -f service/docker-compose.yml up --build
```

## Deploy on GCP

We ran the service on an e2-standard-2 VM (Debian 12, us-east1-b). Build an x86 image (needed on
Apple Silicon), push it to Artifact Registry, then on the VM run the API and nginx containers:

```bash
docker build --platform linux/amd64 -f service/Dockerfile -t <REGION>-docker.pkg.dev/<PROJECT>/<REPO>/api:v2 .
docker push <REGION>-docker.pkg.dev/<PROJECT>/<REPO>/api:v2

# on the VM
sudo docker network create svc
sudo docker run -d --name api --network svc --restart unless-stopped -e WORKERS=2 \
  <REGION>-docker.pkg.dev/<PROJECT>/<REPO>/api:v2
sudo docker run -d --name nginx --network svc --restart unless-stopped -p 8080:80 \
  -v $HOME/nginx.conf:/etc/nginx/conf.d/default.conf:ro nginx:1.27-alpine
```

`nginx.conf` is `service/nginx.conf` with the internal IPs of your load-generator and attack VMs
added to the whitelist (they are not committed).

## API

`POST /predict?model=<name>&defense=<name>&n=<int>` with a multipart field `file` (PNG or `.npy`, 32x32 RGB).

| Parameter | Values | Default |
| --- | --- | --- |
| `model` | `baseline`, `gaussian`, `fast_at`, `robustbench` | `baseline` |
| `defense` | `none`, `jpeg75`, `jpeg50`, `bit5`, `bit4`, `gauss3`, `gauss5` | `none` |
| `n` | number of noise samples; `n > 1` uses randomized smoothing (σ = 0.25) | `1` |

The response contains `label`, `probs` (all 10 classes), `decode_ms`, `preprocess_ms` and
`inference_ms`. JPEG uploads are rejected (HTTP 415), because lossy compression would change the
adversarial perturbation.

## Reproducing the results

All commands run from the repo root.

**Part A – training** (GPU; we used a Colab T4; the recorded final runs are in `train_final_runs.ipynb`):

```bash
python -m models.train --mode baseline      # also: gaussian, fast_at
```

Training cost: `results/train_cost.csv`.

**Part B – defenses and attacks** (GPU; we used a Kaggle T4 via `attacks_defenses/kaggle_partb.ipynb`).
Full commands are in [`attacks_defenses/README.md`](attacks_defenses/README.md).

| Result | File |
| --- | --- |
| Input transforms and smoothing under PGD / adaptive attacks | `results/accuracy.csv`, `results/partb_results.md` |
| Black-box attack and attacker cost | `results/blackbox_summary.csv`, `results/attacker_cost.csv` |
| Offline vs online consistency (35/35 checks) | `results/consistency_results.csv` |

**Part C – load tests, cost and rate limiting.** Run Locust from a separate VM in the same zone
(`pip install -r loadtest/requirements.txt`) and record container CPU with `loadtest/monitor.sh` on the API VM:

```bash
python -m loadtest.run_bench --host http://<API internal IP>:8080 --machine e2-standard-2 \
  --workers 2 --preset all --out results/loadtest_e2-2.csv
python -m loadtest.join_cpu --bench results/loadtest_e2-2.csv --stats <monitor.sh output>
python -m loadtest.plot_results results/loadtest_e2-2_cpu.csv
python -m loadtest.breakeven results/loadtest_e2-2.csv --train-cost-csv results/train_cost.csv --plot
python -m loadtest.tradeoff
python -m loadtest.exp_c_report
```

| Result | File |
| --- | --- |
| Throughput and latency, e2-standard-2 / 4 / 8 | `results/loadtest_e2-{2,4,8}.csv`, `results/figures/loadtest/summary.md` |
| Repeated runs (3 × 8 configurations) | `results/loadtest_e2-2_repeat.csv` |
| Serving cost per request | `results/figures/loadtest/summary.csv`, prices in `service/prices.json` |
| Break-even R* | `results/breakeven.csv`, `results/breakeven_by_machine.md` |
| Attacker vs defender cost | `results/tradeoff.md` |
| Rate-limit enforcement | `results/ratelimit_e2-2.csv` |
| Normal users under attack (experiment C) | `results/ratelimit_expc.md`; run `loadtest/exp_c_attacker.sh` on the attack VM and `loadtest/exp_c_legit.sh` on the load-generator VM within 10 s of each other |
| Several attacker IPs (computed) | `results/ratelimit_multi_ip.md` |

**Demo.** `results/demo/demo.sh` calls a deployed API with clean, adversarial and adaptive-attack
images, compares smoothing latency and sends a burst that triggers the rate limit:

```bash
API=http://<external IP>:8080 bash results/demo/demo.sh
```

## Tests

```bash
python tests/test_partb.py
python tests/test_cost.py
```
