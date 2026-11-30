Validation seeds 5000 to 5049, not test seeds, and nothing here touches either test block. The iql settings were chosen on the randomized validation seeds and the BC variant (release weight and multi-scale inputs) on the nominal validation seeds, both with training seed 0, so the iql rows are optimistic for iql in randomized and the BC rows are optimistic for BC in nominal. The bc_final and bc_offline_success_final rows are the reported BC recipe trained again with the weights after the last of its 20000 steps, as iql keeps. The bc and bc_offline_success rows are the reported checkpoints, which keep the weights with the lowest held-out demo loss.

| policy | condition | success | rate (95% Wilson) | per seed | clean success | clean rate (95% Wilson) | strict success | strict rate (95% Wilson) | no contact at release (share of succ) | release speed mm/s (succ, median) | action change (mean) | force viol. | collision | success | no_grasp | dropped_in_transit | dropped_at_wall | timeout_holding | timeout_other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bc_final | nominal | 102/150 | 0.68 (0.60 to 0.75) | 0.68 / 0.54 / 0.82 | 91/150 | 0.61 (0.53 to 0.68) | 88/150 | 0.59 (0.51 to 0.66) | 0.03 | 11.0 | 0.267 | 0.07 | 0.03 | 102 | 17 | 8 | 2 | 21 | 0 |
| bc | nominal | 84/150 | 0.56 (0.48 to 0.64) | 0.94 / 0.34 / 0.40 | 70/150 | 0.47 (0.39 to 0.55) | 63/150 | 0.42 (0.34 to 0.50) | 0.01 | 8.4 | 0.205 | 0.17 | 0.00 | 84 | 36 | 1 | 12 | 17 | 0 |
| bc_offline_success_final | nominal | 64/150 | 0.43 (0.35 to 0.51) | 0.62 / 0.38 / 0.28 | 52/150 | 0.35 (0.28 to 0.43) | 50/150 | 0.33 (0.26 to 0.41) | 0.00 | 4.5 | 0.127 | 0.08 | 0.00 | 64 | 85 | 0 | 0 | 1 | 0 |
| bc_offline_success | nominal | 31/150 | 0.21 (0.15 to 0.28) | 0.28 / 0.10 / 0.24 | 29/150 | 0.19 (0.14 to 0.26) | 22/150 | 0.15 (0.10 to 0.21) | 0.23 | 6.3 | 0.079 | 0.01 | 0.00 | 31 | 115 | 0 | 1 | 3 | 0 |
| iql | nominal | 131/150 | 0.87 (0.81 to 0.92) | 0.98 / 0.68 / 0.96 | 108/150 | 0.72 (0.64 to 0.79) | 102/150 | 0.68 (0.60 to 0.75) | 0.04 | 12.2 | 0.220 | 0.15 | 0.00 | 131 | 14 | 0 | 4 | 1 | 0 |
| bc_final | randomized | 102/150 | 0.68 (0.60 to 0.75) | 0.70 / 0.64 / 0.70 | 57/150 | 0.38 (0.31 to 0.46) | 50/150 | 0.33 (0.26 to 0.41) | 0.04 | 15.4 | 0.426 | 0.32 | 0.03 | 102 | 19 | 20 | 5 | 4 | 0 |
| bc | randomized | 97/150 | 0.65 (0.57 to 0.72) | 0.88 / 0.72 / 0.34 | 63/150 | 0.42 (0.34 to 0.50) | 49/150 | 0.33 (0.26 to 0.41) | 0.10 | 17.6 | 0.241 | 0.39 | 0.02 | 97 | 13 | 3 | 33 | 4 | 0 |
| bc_offline_success_final | randomized | 87/150 | 0.58 (0.50 to 0.66) | 0.78 / 0.68 / 0.28 | 59/150 | 0.39 (0.32 to 0.47) | 52/150 | 0.35 (0.28 to 0.43) | 0.08 | 8.3 | 0.239 | 0.19 | 0.00 | 87 | 49 | 0 | 0 | 14 | 0 |
| bc_offline_success | randomized | 66/150 | 0.44 (0.36 to 0.52) | 0.54 / 0.46 / 0.32 | 61/150 | 0.41 (0.33 to 0.49) | 53/150 | 0.35 (0.28 to 0.43) | 0.11 | 20.2 | 0.204 | 0.04 | 0.00 | 66 | 78 | 0 | 3 | 3 | 0 |
| iql | randomized | 147/150 | 0.98 (0.94 to 0.99) | 1.00 / 0.96 / 0.98 | 119/150 | 0.79 (0.72 to 0.85) | 107/150 | 0.71 (0.64 to 0.78) | 0.06 | 11.9 | 0.263 | 0.19 | 0.00 | 147 | 2 | 0 | 1 | 0 | 0 |
| bc_final | shifted | 28/150 | 0.19 (0.13 to 0.26) | 0.20 / 0.16 / 0.20 | 15/150 | 0.10 (0.06 to 0.16) | 9/150 | 0.06 (0.03 to 0.11) | 0.00 | 26.9 | 0.735 | 0.20 | 0.18 | 28 | 53 | 45 | 18 | 6 | 0 |
| bc | shifted | 30/150 | 0.20 (0.14 to 0.27) | 0.24 / 0.26 / 0.10 | 19/150 | 0.13 (0.08 to 0.19) | 10/150 | 0.07 (0.04 to 0.12) | 0.20 | 41.9 | 0.331 | 0.27 | 0.12 | 30 | 34 | 21 | 49 | 16 | 0 |
| bc_offline_success_final | shifted | 46/150 | 0.31 (0.24 to 0.38) | 0.56 / 0.32 / 0.04 | 26/150 | 0.17 (0.12 to 0.24) | 20/150 | 0.13 (0.09 to 0.20) | 0.09 | 30.4 | 0.354 | 0.14 | 0.03 | 46 | 72 | 1 | 6 | 25 | 0 |
| bc_offline_success | shifted | 35/150 | 0.23 (0.17 to 0.31) | 0.40 / 0.18 / 0.12 | 32/150 | 0.21 (0.16 to 0.29) | 24/150 | 0.16 (0.11 to 0.23) | 0.09 | 45.0 | 0.308 | 0.02 | 0.00 | 35 | 100 | 0 | 13 | 2 | 0 |
| iql | shifted | 84/150 | 0.56 (0.48 to 0.64) | 0.62 / 0.50 / 0.56 | 66/150 | 0.44 (0.36 to 0.52) | 49/150 | 0.33 (0.26 to 0.41) | 0.05 | 41.7 | 0.320 | 0.12 | 0.01 | 84 | 37 | 0 | 21 | 8 | 0 |

## Validation loss at the best step and at the last step

Validation here is the held-out tenth of each training set, split by whole episode: 5 demonstrations for bc and 34 successful offline episodes for bc_offline_success. Motion is the mean squared error of the six motion numbers. Suction is the mean suction cross-entropy with each release step weighted by 30. The validation loss that picks the best step is their sum, and the best step is where the reported checkpoint stopped. Retraced says whether the final-weight run had the reported run's validation loss at all 400 checks, which makes it the same training run with a different step kept.

| model | training seed | best step | motion at best | suction at best | motion at step 20000 | suction at step 20000 | retraced |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bc | 0 | 3250 | 0.0065 | 0.0775 | 0.0077 | 0.4070 | yes |
| bc | 1 | 1800 | 0.0077 | 0.0568 | 0.0078 | 1.0352 | yes |
| bc | 2 | 1000 | 0.0068 | 0.0560 | 0.0062 | 1.4351 | yes |
| bc_offline_success | 0 | 2300 | 0.0185 | 0.1170 | 0.0183 | 0.5791 | yes |
| bc_offline_success | 1 | 3150 | 0.0167 | 0.1098 | 0.0156 | 0.2769 | yes |
| bc_offline_success | 2 | 1350 | 0.0158 | 0.1074 | 0.0133 | 0.6874 | yes |
