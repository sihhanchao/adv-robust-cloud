# Break-even by machine type

Same training costs (results/train_cost.csv); serving cost at each option's peak throughput on each machine, verified us-east1 prices. Produced with `python -m loadtest.breakeven results/loadtest_e2-N.csv --machine e2-standard-N`.

| machine | option | train_usd | peak_rps | usd_per_1k | breakeven_vs_fast_at |
|---|---|---|---|---|---|
| e2-standard-2 | fast_at | 0.2869 | 38.5 | 0.000483 | (reference) |
| e2-standard-2 | smoothing N=10 | 0.147 | 4.46 | 0.004174 | 37,912 |
| e2-standard-2 | smoothing N=1 | 0.147 | 36.31 | 0.000513 | 4,790,533 |
| e2-standard-4 | fast_at | 0.2869 | 78.29 | 0.000476 | (reference) |
| e2-standard-4 | smoothing N=10 | 0.147 | 9.23 | 0.004032 | 39,335 |
| e2-standard-4 | smoothing N=1 | 0.147 | 78.64 | 0.000473 | never |
| e2-standard-8 | fast_at | 0.2869 | 228.63 | 0.000326 | (reference) |
| e2-standard-8 | smoothing N=10 | 0.147 | 28.71 | 0.002593 | 61,698 |
| e2-standard-8 | smoothing N=1 | 0.147 | 232.03 | 0.000321 | never |
