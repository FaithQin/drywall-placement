## Reward scale diagnostic

IQL on the offline data only, training seed 0, 10000 steps, expectile 0.8, beta 3.0, weight cap 100.0. The first two columns average the last three logged batches. The last four are computed once at the end of training over every offline transition.

| reward scale | mean adv (last logs) | mean weight (last logs) | mean adv | mean weight | weights at cap | weights within 0.5 of 1 |
| --- | --- | --- | --- | --- | --- | --- |
| 1.0 | -0.176 | 1.71 | -0.188 | 1.42 | 0.002 | 0.448 |
| 0.1 | -0.017 | 0.96 | -0.028 | 0.93 | 0.000 | 0.992 |

## Selection on validation seeds

IQL settings scored on 50 validation seeds of the randomized condition, training seed 0, 50000 steps, reward scale 1.0. Chosen by most successes, then fewer force violations, then the smaller beta.

| expectile | beta | success | rate (95% Wilson) | force viol. | collision | mean return | chosen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.7 | 1.0 | 49/50 | 0.98 (0.90 to 1.00) | 0.36 | 0.00 | 12.79 |  |
| 0.7 | 3.0 | 49/50 | 0.98 (0.90 to 1.00) | 0.12 | 0.00 | 13.15 |  |
| 0.7 | 10.0 | 50/50 | 1.00 (0.93 to 1.00) | 0.66 | 0.00 | 12.97 |  |
| 0.9 | 1.0 | 36/50 | 0.72 (0.58 to 0.83) | 0.18 | 0.00 | 8.57 |  |
| 0.9 | 3.0 | 50/50 | 1.00 (0.93 to 1.00) | 0.24 | 0.00 | 13.37 | yes |
| 0.9 | 10.0 | 42/50 | 0.84 (0.71 to 0.92) | 0.22 | 0.00 | 11.27 |  |
