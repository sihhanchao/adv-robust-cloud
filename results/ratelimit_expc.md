# Rate-limit experiment C: does the limit protect normal users?

4 normal users at ~20% of the VM's capacity; one attacker with 8 closed-loop users; nginx limit 10 req/s per IP (burst 20).

| config | scenario | legit_rps | legit_p50_ms | legit_p95_ms | legit_errors | attacker_ok_rps | attacker_429 |
|---|---|---|---|---|---|---|---|
| baseline | no attacker | 7.967 | 38.03 | 56.22 | 0 |  |  |
| baseline | attacker, rate limited | 7.992 | 49.05 | 90.79 | 0 | 9.982 | 56756 |
| baseline | attacker, not limited | 7.983 | 320.73 | 455.79 | 0 | 26.735 | 0 |
| smoothing N=10 | no attacker | 1.0 | 257.21 | 273.06 | 0 |  |  |
| smoothing N=10 | attacker, rate limited | 0.992 | 3391.49 | 4170.68 | 0 | 2.812 | 0 |
| smoothing N=10 | attacker, not limited | 0.992 | 2286.37 | 2608.44 | 0 | 3.694 | 0 |
