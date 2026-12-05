# Attacker vs defender cost per defense

Machine e2-standard-2 ($0.06701142/h, prices verified: True). Defender cost per 1k at each defense's peak throughput. Attacker pays $1.5/1k requests (Google Cloud Vision API, Label Detection, USD 1.50 per 1000 units (1,001-5M units/month), cloud.google.com/vision/pricing, accessed 2026-12-01). Black-box attack: Square, eps 8/255, <=1000 queries/image, 100 images (B). Rate limit measured at 9.94 req/s per IP; time under the limit is a lower bound (back-off after 429s is not counted). robustbench is a public pretrained model, so its training cost to us is 0. Smoothing was not attacked (its outputs are random).

| defense | clean_acc | whitebox_robust_acc_eps2 | train_usd | p50_ms_1user | capacity_rps | defender_usd_per_1k | blackbox_robust_acc_eps8 | queries_per_success | attacker_usd_per_success | defender_usd_per_success | cost_ratio_attacker_to_defender | attack_rps_unlimited | sec_per_success_unlimited | sec_per_success_rate_limited |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.95 | 0.059 | 0.1461 | 33.9 | 38.7 | 0.000481 | 0.03 | 207.4 | 0.311 | 9.97e-05 | 3120 | 27.5 | 7.6 | 20.9 |
| baseline + jpeg50 | 0.7465 | 0.5105 | 0.1461 | 33.8 | 37.4 | 0.000498 | 0.03 | 137.4 | 0.2061 | 6.85e-05 | 3010 | 26.9 | 5.1 | 13.8 |
| fast_at | 0.793 | 0.714 | 0.2869 | 32.8 | 38.5 | 0.000483 | 0.62 | 3061.6 | 4.5924 | 0.0014802 | 3102 | 26.1 | 117.2 | 308.0 |
| robustbench | 0.847 | 0.8035 | 0.0 | 33.6 | 37.9 | 0.000491 |  |  |  |  |  |  |  |  |
| smoothing N=10 | 0.837 | 0.724 | 0.147 | 256.6 | 4.5 | 0.004174 |  |  |  |  |  |  |  |  |
