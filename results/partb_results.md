# Part B results: input transforms, randomized smoothing, fast_at

Data: `results/accuracy.csv`. Figures: `results/figures/`.
Kaggle T4, 2026-11-24, models from the Kaggle dataset `derekbian/adv-weight` (trained with data augmentation).

**Setup.**
- Threat model: L-inf, untargeted, eps in {2, 4, 8}/255.
- Attacks: 50-step PGD with step size 2.5 * eps / 50. EOT-PGD uses 16 noise draws per step.
- Strength check: going from 10 to 50 steps and from 8 to 16 EOT draws changed accuracy by at most 5 points.
- Test images come from the fixed subset in `common/attack_config.py`:
  - Input transforms and fast_at: 2000 images (about ±1 point).
  - Randomized smoothing: 1000 images (about ±1.5 points).
- Every adversarial example is quantized to 8 bits before evaluation.

## Input transforms on the baseline (clean 95.0%)

Each cell shows accuracy under plain PGD → accuracy under the adaptive attack. Plain PGD is crafted on the undefended model; the adaptive attack is BPDA for JPEG and bit depth, and the true gradient for Gaussian blur.

| defense | clean | eps = 2/255 | eps = 4/255 | eps = 8/255 |
|---|---|---|---|---|
| none | 95.0 | 5.9 | 0.1 | 0.0 |
| jpeg75 | 82.3 | 72.2 → **49.3** | 62.0 → **22.6** | 44.9 → **2.3** |
| jpeg50 | 74.7 | 69.1 → **51.1** | 65.4 → **32.1** | 58.9 → **7.9** |
| bit5 | 94.5 | 10.4 → 9.2 | 0.4 → 0.5 | 0.0 → 0.0 |
| bit4 | 92.5 | 24.0 → 11.8 | 2.0 → 1.1 | 0.0 → 0.0 |
| gauss3 | 93.6 | 23.4 → 13.4 | 2.4 → 0.7 | 0.0 → 0.0 |
| gauss5 | 77.5 | 58.0 → **13.8** | 40.0 → **1.2** | 22.2 → **0.0** |

## Randomized smoothing (gaussian model, sigma = 0.25) vs adversarial training

| | clean | eps = 2/255 | eps = 4/255 | eps = 8/255 |
|---|---|---|---|---|
| smoothing, N = 1 | 80.7 | 69.5 | 53.0 | 26.2 |
| smoothing, N = 10 | 83.7 | 72.4 | 56.5 | 24.8 |
| smoothing, N = 100 | 84.4 | 72.6 | 55.4 | 24.9 |
| fast_at (PGD) | 79.3 | 71.4 | 63.3 | 43.4 |
| robustbench Sehwag2021Proxy_R18 (PGD) | 84.7 | 80.4 | 74.5 | 58.6 |

## Findings

1. **Plain PGD overstates input-transform defenses.**
   - jpeg50 at eps = 8/255 drops from 58.9% to 7.9% under BPDA.
   - gauss5 at eps = 2/255 drops from 58.0% to 13.8% under the true-gradient attack.
2. **Bit-depth reduction and mild blur give almost no robustness**, even against plain PGD.
3. **jpeg50 is the most robust input transform**, but costs 20 points of clean accuracy and stays far below fast_at at every eps. jpeg75 is the gentler alternative.
4. **Randomized smoothing matches fast_at at eps = 2/255.**
   - N = 10 reaches 72.4% against fast_at's 71.4%, with higher clean accuracy (83.7% vs 79.3%).
   - At eps = 4/255 and 8/255 it falls well behind (56.5% vs 63.3%, and 24.8% vs 43.4%).
5. **Our fast adversarial training sits well below a published ResNet-18 robust model.**
   - RobustBench `Sehwag2021Proxy_R18` keeps 58.6% at eps = 8/255 with 84.7% clean accuracy; fast_at keeps 43.4% with 79.3%.
   - fast_at is far cheaper to train than the published model; the cost analysis weighs that trade-off.
   - Our 50-step PGD gives 58.6%, close to the AutoAttack accuracy RobustBench reports for this model (about 55.5%). This is another sign that our attack setting is strong.
6. **N = 10 is enough for smoothing.** N = 100 gives no gain in clean or robust accuracy at 10x the inference work. N = 1 loses about 3 points in both.

## For the system and cost analysis (Part C)

- **Black-box targets and load tests:** baseline, baseline + jpeg50 (most robust transform), and fast_at.
- **Break-even comparison:** randomized smoothing at **N = 10** vs fast_at at **eps = 2/255**, where their robustness is comparable (72.4% vs 71.4%).
  - N = 1 (69.5%) is a cheaper sensitivity point.
  - At eps = 4/255 and 8/255 no smoothing setting matches fast_at, so report cost per robust-accuracy point there instead.

## Offline vs online consistency

Data: `results/consistency_results.csv`, produced by `attacks_defenses/consistency_check.py`.

The check sends the same 50 test images to the API and through the offline path, using the same weights, `DEFENSES` and `common/io.py` decode. It then compares the predicted labels and class probabilities.

| API | date | models x defenses | label agreement | max prob. difference |
|---|---|---|---|---|
| local uvicorn (MacBook Air) | 11/23 | baseline, gaussian x 7 | 50/50 in all 14 | 0 |
| GCP e2-standard-2, us-east1 (Docker + nginx) | 11/30 | baseline, gaussian, fast_at x 7 | 50/50 in all 21 | <= 1.1e-6 |

The online service returns the same predictions as the offline evaluation, so the offline robustness numbers above apply to the deployed API.
- The small cloud differences come from x86 vs ARM floating point. They are well below the 1e-4 tolerance.
- Randomized smoothing (gaussian, n = 10) returns 10 vote shares that sum to 1.

## Black-box attack through the deployed API

Data: `results/blackbox_images.csv`, `results/blackbox_summary.csv`, run log `results/blackbox_run.log`.

**Setup.**
- Attack: Square (score-based, L-inf, eps = 8/255) against the GCP API at `10.142.0.2:8080`.
- Attacker: a whitelisted e2-small VM in us-east1, so no requests were rate limited.
- Budget: 100 test images per target, at most 1000 queries per image. Each image is attacked separately, so query counts are exact.
- Each query sends a lossless PNG and reads back the returned class probabilities.

| target | clean | attack success | accuracy under attack | queries per success (median / mean) | queries per success incl. failed attempts |
|---|---|---|---|---|---|
| baseline | 98% | 96.9% | 3% | 101 / 176 | 207 |
| baseline + jpeg50 | 77% | 96.1% | 3% | 33 / 96 | 137 |
| fast_at | 84% | 26.2% | 62% | 84 / 231 | 3,062 |

**Attacker cost.**
- Assumed price: USD 1.50 per 1000 requests, Google Cloud Vision Label Detection list price for 1,001 to 5M units/month (cloud.google.com/vision/pricing, accessed 2026-12-01).
- Time per success assumes the attacker is held to the API's 10 requests/s rate limit.

| target | USD per successful attack | minutes per success at 10 req/s |
|---|---|---|
| baseline | 0.31 | 0.35 |
| baseline + jpeg50 | 0.21 | 0.23 |
| fast_at | 4.59 | 5.1 |

**Findings.**
1. An attacker who only sees the API's probabilities breaks the undefended model on 97% of images, typically within about 100 queries, for about 30 cents per success.
2. JPEG compression does not help in the black-box setting. It lowers clean accuracy, and the attack needs even fewer queries (median 33).
3. Adversarial training is the only defense that holds up.
   - Within 1000 queries only 26% of fast_at's correctly classified images are broken.
   - Each success costs about 15x more queries and money than on the undefended model.
4. The black-box attack is weaker than white-box PGD on fast_at: 62% accuracy under attack, against 43.4% under white-box PGD. A larger query budget would push this number down, so the 62% is an upper bound on black-box robustness.
5. These numbers come from 100 images each, so clean accuracy differs slightly from the 2000-image runs (about ±4 points).
