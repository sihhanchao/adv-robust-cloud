# Experiment D: attack time vs number of attacker IPs

Each IP is held to 9.94 req/s; the total cannot exceed the server's measured peak throughput on e2-standard-2, at which point the attack also slows normal users down (experiment C). Lower bound on time: back-off after 429s is not counted.

| defense | ips | attack_rps | capped_by_server | queries_per_success | sec_per_success | successes_per_hour |
|---|---|---|---|---|---|---|
| baseline | 1 | 9.94 | False | 207.4 | 20.9 | 172.5 |
| baseline | 2 | 19.88 | False | 207.4 | 10.4 | 345.1 |
| baseline | 3 | 29.82 | False | 207.4 | 7.0 | 517.6 |
| baseline | 4 | 38.73 | True | 207.4 | 5.4 | 672.3 |
| baseline | 6 | 38.73 | True | 207.4 | 5.4 | 672.3 |
| baseline | 8 | 38.73 | True | 207.4 | 5.4 | 672.3 |
| baseline + jpeg50 | 1 | 9.94 | False | 137.4 | 13.8 | 260.4 |
| baseline + jpeg50 | 2 | 19.88 | False | 137.4 | 6.9 | 520.9 |
| baseline + jpeg50 | 3 | 29.82 | False | 137.4 | 4.6 | 781.3 |
| baseline + jpeg50 | 4 | 37.35 | True | 137.4 | 3.7 | 978.7 |
| baseline + jpeg50 | 6 | 37.35 | True | 137.4 | 3.7 | 978.7 |
| baseline + jpeg50 | 8 | 37.35 | True | 137.4 | 3.7 | 978.7 |
| fast_at | 1 | 9.94 | False | 3061.6 | 308.0 | 11.7 |
| fast_at | 2 | 19.88 | False | 3061.6 | 154.0 | 23.4 |
| fast_at | 3 | 29.82 | False | 3061.6 | 102.7 | 35.1 |
| fast_at | 4 | 38.5 | True | 3061.6 | 79.5 | 45.3 |
| fast_at | 6 | 38.5 | True | 3061.6 | 79.5 | 45.3 |
| fast_at | 8 | 38.5 | True | 3061.6 | 79.5 | 45.3 |
