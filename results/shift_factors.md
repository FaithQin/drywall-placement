Validation seeds 5000 to 5049, one shift factor at a time on top of nominal: heavy panel (3.0 to 3.5 kg), noisy estimates (4 mm, 0.01 rad), wide poses (panel xy 0.09 m, yaw 0.5 rad, target 0.12 by 0.09 m). Diagnosis only, nothing was chosen from it.

| policy | condition | success | rate (95% Wilson) | per seed | clean success | clean rate (95% Wilson) | force viol. | collision | success | no_grasp | dropped_in_transit | dropped_at_wall | timeout_holding | timeout_other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scripted | heavy panel | 49/50 | 0.98 (0.90 to 1.00) | - | 49/50 | 0.98 (0.90 to 1.00) | 0.00 | 0.00 | 49 | 0 | 0 | 0 | 1 | 0 |
| bc | heavy panel | 51/150 | 0.34 (0.27 to 0.42) | 0.80 / 0.08 / 0.14 | 44/150 | 0.29 (0.23 to 0.37) | 0.08 | 0.01 | 51 | 36 | 2 | 15 | 46 | 0 |
| iql | heavy panel | 107/150 | 0.71 (0.64 to 0.78) | 0.86 / 0.34 / 0.94 | 96/150 | 0.64 (0.56 to 0.71) | 0.08 | 0.00 | 107 | 14 | 0 | 4 | 25 | 0 |
| bc_iql | heavy panel | 130/150 | 0.87 (0.80 to 0.91) | 1.00 / 0.64 / 0.96 | 98/150 | 0.65 (0.57 to 0.72) | 0.21 | 0.00 | 130 | 2 | 0 | 0 | 18 | 0 |
| scripted | noisy estimates | 26/50 | 0.52 (0.39 to 0.65) | - | 26/50 | 0.52 (0.39 to 0.65) | 0.00 | 0.00 | 26 | 14 | 0 | 5 | 5 | 0 |
| bc | noisy estimates | 62/150 | 0.41 (0.34 to 0.49) | 0.56 / 0.48 / 0.20 | 32/150 | 0.21 (0.16 to 0.29) | 0.44 | 0.08 | 62 | 15 | 21 | 45 | 7 | 0 |
| iql | noisy estimates | 122/150 | 0.81 (0.74 to 0.87) | 0.88 / 0.74 / 0.82 | 93/150 | 0.62 (0.54 to 0.69) | 0.20 | 0.00 | 122 | 16 | 0 | 11 | 1 | 0 |
| bc_iql | noisy estimates | 124/150 | 0.83 (0.76 to 0.88) | 0.92 / 0.74 / 0.82 | 83/150 | 0.55 (0.47 to 0.63) | 0.27 | 0.00 | 124 | 3 | 0 | 19 | 4 | 0 |
| scripted | wide poses | 50/50 | 1.00 (0.93 to 1.00) | - | 50/50 | 1.00 (0.93 to 1.00) | 0.00 | 0.00 | 50 | 0 | 0 | 0 | 0 | 0 |
| bc | wide poses | 53/150 | 0.35 (0.28 to 0.43) | 0.62 / 0.20 / 0.24 | 43/150 | 0.29 (0.22 to 0.36) | 0.22 | 0.08 | 53 | 51 | 7 | 13 | 26 | 0 |
| iql | wide poses | 112/150 | 0.75 (0.67 to 0.81) | 0.70 / 0.66 / 0.88 | 92/150 | 0.61 (0.53 to 0.69) | 0.13 | 0.00 | 112 | 34 | 0 | 3 | 1 | 0 |
| bc_iql | wide poses | 117/150 | 0.78 (0.71 to 0.84) | 0.84 / 0.66 / 0.84 | 75/150 | 0.50 (0.42 to 0.58) | 0.29 | 0.01 | 117 | 25 | 0 | 2 | 6 | 0 |
