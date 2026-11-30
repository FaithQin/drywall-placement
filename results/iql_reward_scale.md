## Reward scale diagnostic

IQL on the offline data only, training seed 0, 10000 steps, expectile 0.8, beta 3.0, weight cap 100.0. The first two columns average the last three logged batches. The last four are computed once at the end of training over every offline transition.

| reward scale | mean adv (last logs) | mean weight (last logs) | mean adv | mean weight | weights at cap | weights within 0.5 of 1 |
| --- | --- | --- | --- | --- | --- | --- |
| 1.0 | -0.176 | 1.71 | -0.188 | 1.42 | 0.002 | 0.448 |
| 0.1 | -0.017 | 0.96 | -0.028 | 0.93 | 0.000 | 0.992 |
