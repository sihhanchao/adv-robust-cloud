# Part B: defenses, adaptive attacks and robustness evaluation

Owner: Yiran Jiao. All commands run from the repo root (`python -m attacks_defenses.<script>`).

## Files

| File | Purpose |
|---|---|
| `common/attack_config.py` | Shared constants: test subset, eps list, PGD settings, sigma, N list, certification and Square settings |
| `common/io.py` | uint8 quantization, PNG / npy encode-decode, fixed CIFAR-10 test subset (shared with A and C) |
| `attacks_defenses/model_zoo.py` | `get_model(name)`: A's `models.load.load_model` if present, else RobustBench stand-ins |
| `attacks_defenses/defenses.py` | `DEFENSES` dict: `none`, `jpeg75`, `jpeg50`, `bit5`, `bit4`, `gauss3`, `gauss5` |
| `attacks_defenses/smoothing.py` | `smoothed_predict(model, x, n, sigma)`: majority vote, returns labels and vote fractions |
| `attacks_defenses/adaptive.py` | `pgd`, `fgsm`, BPDA wrapper, `DefendedModel`, `eot_pgd` |
| `attacks_defenses/gen_pgd.py` | White-box FGSM/PGD examples, saved as `adv/{model}_{attack}_{eps}.pt` |
| `attacks_defenses/evaluate.py` | Input-transform and randomized-smoothing experiments, written to `results/accuracy.csv` |
| `attacks_defenses/blackbox.py` | Square attack through the API (or a local stand-in), with exact per-image query counts |
| `attacks_defenses/certify.py` | Cohen CERTIFY, L2 certified accuracy and the matching L-inf eps (stretch goal) |
| `attacks_defenses/attacker_cost.py` | Queries and USD per successful attack (stretch goal) |
| `attacks_defenses/plot_results.py` | Figures for the report |
| `attacks_defenses/make_demo.py` | Demo images: clean vs adversarial examples, panel for slides, PNGs for the live API demo |
| `attacks_defenses/consistency_check.py` | Offline vs API predictions on the same images (11/23 integration test) |
| `attacks_defenses/kaggle_partb.ipynb` | Runs the experiments on a Kaggle GPU and packs the results |
| `tests/test_partb.py` | Smoke tests with a tiny random model and no downloads |

## Setup

```bash
pip install -r attacks_defenses/requirements.txt
python tests/test_partb.py          # should end with "all tests passed"
```

Input-transform settings: `gauss3` = 3x3 kernel, sigma 0.5; `gauss5` = 5x5 kernel, sigma 0.7 (sigma 0.8 cost ~38 points of clean accuracy on the stand-in baseline).

Until A's `models/load.py` exists, `get_model` falls back to RobustBench stand-ins: `baseline` uses `Standard`, `fast_at` uses `Wong2020Fast`, and `robustbench` uses `Sehwag2021Proxy_R18`. Set `PARTB_USE_STUB=1` to force the stand-ins. There is no stand-in for `gaussian`, so randomized-smoothing numbers only mean something once A's Gaussian model arrives.

## Experiments (core)

```bash
# 1. Oblivious PGD examples on the baseline (skip if A already uploaded adv/baseline_pgd_*.pt)
python -m attacks_defenses.gen_pgd --model baseline

# 2. Input transforms: clean, plain PGD, adaptive (BPDA for JPEG / bit depth, true gradient for blur)
python -m attacks_defenses.evaluate --exp transforms --models baseline --steps 50

# 3. Randomized smoothing: EOT-PGD, evaluated at N = 1, 10, 100 (GPU recommended; use --n 500 on CPU)
python -m attacks_defenses.evaluate --exp smoothing --n 1000 --steps 50 --eot 16 --bs 100   # bs x eot images per step must fit in GPU memory

# 3b. Attack strength check (done 11/22): 10 -> 50 steps, 8 -> 16 EOT draws changed accuracy by <= 5 points,
#     so the final runs above use --steps 50 (and --eot 16 for smoothing)
python -m attacks_defenses.evaluate --exp smoothing --n 100 --steps 50 --eot 16
python -m attacks_defenses.evaluate --exp transforms --models baseline --defenses jpeg75 jpeg50 gauss5 --n 200 --steps 50

# 4. Black box: offline dry run first, then from the whitelisted VM against the API
python -m attacks_defenses.blackbox --targets baseline:none --n 20
python -m attacks_defenses.blackbox --url http://<API_INTERNAL_IP> --targets baseline:none baseline:<best_transform> fast_at:none

# 5. Figures
python -m attacks_defenses.plot_results --model baseline
```

## Stretch goals

```bash
python -m attacks_defenses.certify --model gaussian       # Kaggle GPU, 500 images, n = 10,000
python -m attacks_defenses.attacker_cost --price-per-1k <USD> --price-source "<provider, product, date>" [--rate-limit-rps 5]
```

## Agreements with A and C

- **Models (A).** Models take `[N,3,32,32]` input in `[0,1]` and normalize internally. The Gaussian model is trained with N(0, 0.25²) noise added and **not clipped** to [0,1]; `smoothed_predict` does not clip either.
- **Adversarial example files (A).** `adv/{model}_{attack}_{eps}.pt` contains `x_adv` (uint8), `y` and `idx`. `idx` must equal `fixed_subset_indices(n)`; `evaluate.py` checks this.
- **API (C).** `POST /predict?model=&defense=&n=` takes a multipart field `file` (PNG or npy) and returns `probs`, a list of 10 floats in class order. For randomized smoothing, `probs` holds the vote fractions. If C uses a different field name, pass `--field`.
- **API code (C).**
  ```python
  from attacks_defenses.defenses import DEFENSES
  from attacks_defenses.smoothing import smoothed_predict
  logits = model(DEFENSES[defense](x))           # input transforms
  label, frac = smoothed_predict(model, x, n)    # randomized smoothing
  ```

## Outputs

- `results/accuracy.csv` has the columns: exp, model, defense, attack, eps (/255), n_rs, eot, n_images, acc, seconds, timestamp.
- Attack names in that file:
  - `clean`
  - `pgd_oblivious`: PGD on the undefended model, then evaluated with the defense
  - `bpda_pgd`
  - `pgd_true_grad`
  - `eot_pgd`
- The report quotes the strongest attack for each defense.
