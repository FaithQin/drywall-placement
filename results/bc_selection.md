Behaviour cloning learning rate, all 50 demos, training seed 0, 20000 steps, judged on the loss of the held-out demos only.

| lr | best val loss | at step | final val loss | final train loss | chosen |
| --- | --- | --- | --- | --- | --- |
| 0.001 | 0.0654 | 650 | 0.4371 | 0.0004 |  |
| 0.0003 | 0.0644 | 1500 | 0.3837 | 0.0006 | yes |

## Release weight

Held steps divided by release steps in the converted demonstrations, capped at 30: 30.00. The same number is used for every BC and IQL model that uses the weight.

## Variant ladder

Training seed 0, all demos, lr 0.0003, 20000 steps, scored on 50 validation seeds of the nominal condition. Ties go to the simpler row.

| row | variant | success | rate (95% Wilson) | success | no_grasp | dropped_in_transit | dropped_at_wall | timeout_holding | timeout_other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | plain BC | 0/50 | 0.00 (0.00 to 0.07) | 0 | 1 | 0 | 0 | 49 | 0 |
| B | A plus the release weight | 0/50 | 0.00 (0.00 to 0.07) | 0 | 10 | 2 | 38 | 0 | 0 |
| C | B plus multi-scale inputs | 47/50 | 0.94 (0.84 to 0.98) | 47 | 0 | 0 | 1 | 2 | 0 |
