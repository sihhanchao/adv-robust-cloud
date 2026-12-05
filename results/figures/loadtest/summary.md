# Load test summary

Cost at each configuration's peak throughput; accuracy from results/accuracy.csv (strongest attack at eps = 2/255).
| machine | config | model | defense | n | peak_rps | peak_at_users | p50_ms_1user | p95_ms_1user | p95_ms_at_peak | usd_per_1k | clean_acc | robust_acc_eps2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e2-standard-2 | baseline | baseline | none | 1 | 38.7 | 32 | 33.9 | 49.3 | 874.2 | 0.000481 | 0.95 | 0.059 |
| e2-standard-2 | baseline + jpeg75 | baseline | jpeg75 | 1 | 38.1 | 32 | 33.2 | 37.9 | 881.1 | 0.000489 | 0.8225 | 0.493 |
| e2-standard-2 | baseline + jpeg50 | baseline | jpeg50 | 1 | 37.4 | 8 | 33.8 | 39.6 | 234.9 | 0.000498 | 0.7465 | 0.5105 |
| e2-standard-2 | baseline + bit5 | baseline | bit5 | 1 | 26.1 | 8 | 46.2 | 51.4 | 334.9 | 0.000713 | 0.9445 | 0.0915 |
| e2-standard-2 | baseline + bit4 | baseline | bit4 | 1 | 26.4 | 8 | 46.4 | 54.7 | 336.0 | 0.000704 | 0.9245 | 0.1175 |
| e2-standard-2 | baseline + gauss3 | baseline | gauss3 | 1 | 37.9 | 8 | 33.0 | 37.6 | 235.1 | 0.000491 | 0.936 | 0.134 |
| e2-standard-2 | baseline + gauss5 | baseline | gauss5 | 1 | 38.3 | 8 | 32.4 | 35.8 | 230.4 | 0.000487 | 0.7745 | 0.138 |
| e2-standard-2 | fast_at | fast_at | none | 1 | 38.5 | 8 | 32.8 | 36.0 | 222.1 | 0.000483 | 0.793 | 0.714 |
| e2-standard-2 | robustbench | robustbench | none | 1 | 37.9 | 8 | 33.6 | 39.0 | 231.5 | 0.000491 | 0.847 | 0.8035 |
| e2-standard-2 | smoothing N=1 | gaussian | none | 1 | 36.3 | 32 | 33.0 | 39.6 | 1019.0 | 0.000513 | 0.807 | 0.695 |
| e2-standard-2 | smoothing N=5 | gaussian | none | 5 | 9.0 | 8 | 131.4 | 146.4 | 933.1 | 0.002068 |  |  |
| e2-standard-2 | smoothing N=10 | gaussian | none | 10 | 4.5 | 32 | 256.6 | 271.8 | 7299.4 | 0.004174 | 0.837 | 0.724 |
| e2-standard-2 | smoothing N=25 | gaussian | none | 25 | 1.8 | 32 | 617.5 | 652.9 | 17752.0 | 0.010155 |  |  |
| e2-standard-2 | smoothing N=50 | gaussian | none | 50 | 0.9 | 32 | 1198.0 | 1256.1 | 34518.1 | 0.019656 |  |  |
| e2-standard-2 | smoothing N=100 | gaussian | none | 100 | 0.5 | 8 | 2356.3 | 2465.1 | 17252.1 | 0.03878 | 0.844 | 0.726 |
| e2-standard-4 | baseline | baseline | none | 1 | 78.0 | 32 | 32.9 | 35.1 | 426.7 | 0.000477 | 0.95 | 0.059 |
| e2-standard-4 | baseline + jpeg50 | baseline | jpeg50 | 1 | 77.1 | 32 | 33.3 | 35.3 | 430.9 | 0.000483 | 0.7465 | 0.5105 |
| e2-standard-4 | fast_at | fast_at | none | 1 | 78.3 | 32 | 32.7 | 35.5 | 425.8 | 0.000476 | 0.793 | 0.714 |
| e2-standard-4 | smoothing N=1 | gaussian | none | 1 | 78.6 | 32 | 32.2 | 34.4 | 423.3 | 0.000473 | 0.807 | 0.695 |
| e2-standard-4 | smoothing N=10 | gaussian | none | 10 | 9.2 | 8 | 252.6 | 260.5 | 1089.7 | 0.004032 | 0.837 | 0.724 |
| e2-standard-8 | baseline | baseline | none | 1 | 226.0 | 32 | 23.1 | 25.2 | 149.6 | 0.000329 | 0.95 | 0.059 |
| e2-standard-8 | baseline + jpeg50 | baseline | jpeg50 | 1 | 225.8 | 32 | 23.4 | 25.7 | 149.2 | 0.00033 | 0.7465 | 0.5105 |
| e2-standard-8 | fast_at | fast_at | none | 1 | 228.6 | 32 | 23.2 | 25.8 | 147.8 | 0.000326 | 0.793 | 0.714 |
| e2-standard-8 | smoothing N=1 | gaussian | none | 1 | 232.0 | 32 | 23.1 | 25.3 | 145.0 | 0.000321 | 0.807 | 0.695 |
| e2-standard-8 | smoothing N=10 | gaussian | none | 10 | 28.7 | 8 | 158.7 | 165.8 | 290.1 | 0.002593 | 0.837 | 0.724 |
