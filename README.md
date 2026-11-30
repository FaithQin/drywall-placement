# Drywall panel placement from demonstrations and offline RL

Faith Qin, November 30, 2026

This repo is a MuJoCo simulation of drywall placement in which a 6-DoF arm with a suction pad picks a 0.6 m x 0.4 m drywall panel off a rack, turns it upright and places it flush on a wall inside a target region. It synthesises handheld UMI-style demonstrations of the task and converts them to robot data, trains behaviour cloning (BC) on them and Implicit Q-Learning (IQL) on a fixed offline dataset, and evaluates every policy on held-out seeds under three conditions.

![IQL rollout](media/iql_rollout.gif)

A captioned walkthrough of the cell, a scripted demonstration, both learned policies, the matched control and two failure cases runs 3 min 3 s. [Watch it in the browser](https://faithqin.github.io/drywall-placement/media/demo.mp4), or find the file at [`media/demo.mp4`](media/demo.mp4) (17 MB).

## Result

IQL trained on the offline data places the panel in 90 percent of nominal test episodes, and in 71 percent under the strict measure, which also requires wall contact, a nearly still panel and no force violation or collision. A matched control that runs IQL's own code without the advantage weighting reaches 15 percent on nominal validation seeds against IQL's 87, and BC trained only on the successful offline episodes reaches 43 percent, which closes a bit under half of that gap. BC's reported numbers are understated by its early-stopping rule, and with final weights BC from 50 demonstrations rises on nominal validation seeds from 0.56 to 0.68 success and from 0.42 to 0.59 strict. I'd ship IQL from scratch, because it leads on clean and strict success on nominal and randomized, with fewer force violations than IQL started from BC, and I'd run it with a guarded final move and a force limit below it.

Full tables are in `results/table.md`, and the comparison is in the report.

## What is in the repo

| Path | Contents |
| --- | --- |
| `drywall/` | scene and environment, Cartesian controller, observation layout, scripted demonstrator, demonstration format and conversion, reward relabelling, datasets, networks, BC, IQL, rollouts, evaluation, and the seeds and chosen settings (`experiment.py`) |
| `drywall/assets/scene.xml` | the MuJoCo cell with the arm, pedestal, rack, wall, panel, target marker, suction and fixture welds |
| `scripts/01_collect_demos.py` | scripted demonstrations as handheld-style recordings, converted back to robot data and relabelled with rewards |
| `scripts/02_train_bc.py` | BC on all 50 demonstrations and on the first 10 and 20, three training seeds. `--select` compares learning rates and `--ladder` compares policy variants |
| `scripts/03_collect_offline.py` | the fixed offline dataset from four mixed-quality sources on the randomized condition |
| `scripts/04_train_iql.py` | IQL, BC on the offline data, and IQL started from BC. `--diagnose` checks the reward scale and `--select` picks expectile and beta |
| `scripts/05_evaluate.py` | the evaluation on the first test block. `--from-recorded` rebuilds the tables from the recorded episodes without running any, and `--replay` reruns the recorded episodes exactly to log contact, release speed and action change |
| `scripts/06_make_figures.py` | figures, and GIFs made by replaying recorded test episodes |
| `scripts/07_supplementary.py` | BC on the successful offline episodes on the second test block, the per-factor shift breakdown on validation seeds, `--matched` for the matched control on validation seeds, `--bc-final` for BC retrained with its final weights on validation seeds, `--replay` for the exact replay of the second block |
| `scripts/run_all.sh` | runs scripts 01 to 07 in order |
| `scripts/record_rollout.py` | records one scripted episode as a GIF |
| `tests/` | 236 pytest tests, including a quick run of the whole pipeline in a temporary folder |
| `docs/design_notes.md` | observation and action tables, controller, reward, conversion, assumptions, network, evaluation protocol, limitations, guide to `results/` |
| `report/report.md` | the four-page report (`report/build.sh` makes `report/report.pdf`) |
| `report/deployment_proposal.md` | the deployment and sim-to-real proposal |
| `media/` | rollout GIFs and the captioned walkthrough video `demo.mp4` |
| `results/bc_final_weights.md` | BC and filtered offline BC retrained with final weights, on validation seeds, with the validation loss split into motion and suction |

## Reproducing

Setup (Python 3.12, CPU only):

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q            # add -m "not slow" to skip the longer rollouts
```

The smoke test runs every script at tiny sizes in a folder of your choice and takes about a minute.

```
bash scripts/run_all.sh --quick --out-root /tmp/drywall_quick
```

The settings chosen for the reported run live in `drywall/experiment.py` (BC learning rate 3e-4, release weight and multi-scale inputs on, IQL expectile 0.9, beta 3, reward scale 1), so `bash scripts/run_all.sh` from the repo root reproduces it, and these are the same steps one at a time.

```
python scripts/01_collect_demos.py
python scripts/02_train_bc.py
python scripts/03_collect_offline.py
python scripts/04_train_iql.py
python scripts/05_evaluate.py
python scripts/06_make_figures.py
python scripts/07_supplementary.py             # second test block control, shift breakdown, matched control
```

`python scripts/07_supplementary.py --matched` runs only the matched control, and `python scripts/07_supplementary.py --bc-final` runs only the final-weights BC check behind `results/bc_final_weights.md`. The selection runs that chose the settings all use validation seeds.

```
python scripts/02_train_bc.py --select                    # learning rate, by held-out demonstration loss
python scripts/02_train_bc.py --ladder                    # BC variant, by rollouts on nominal validation seeds
python scripts/04_train_iql.py --diagnose 1.0,0.1 --steps 10000   # reward scale, no rollouts
python scripts/04_train_iql.py --select                   # expectile and beta, by rollouts on randomized validation seeds
```

The contact, release speed and action change columns come from exact replays of the recorded test episodes, after which the tables are rebuilt.

```
python scripts/05_evaluate.py --replay
python scripts/07_supplementary.py --replay
python scripts/05_evaluate.py --from-recorded
```

The two scripted GIFs come from `scripts/record_rollout.py`.

```
python scripts/record_rollout.py --seed 0 --out media/scripted_rollout.gif
python scripts/record_rollout.py --seed 1 --early-release-prob 0.1 --out media/scripted_failure.gif
```

Every script takes `--out-root DIR` to write somewhere other than the repo and `--quick` for the tiny sizes, and `PYTHON` sets the interpreter for `run_all.sh`. On a laptop CPU, scripts 01 to 06 took about 90 minutes, 07 took about 8 minutes without its matched control and about 50 minutes for the matched control, and the two exact replays took about an hour.

Outputs land in `data/`, `checkpoints/`, `results/` and `media/`, and `docs/design_notes.md` section 14 lists what each results file holds, though the run logs under `results/logs/` aren't part of the repository. Building the report PDF with `report/build.sh` needs pandoc and Google Chrome, and nothing else needs them.

Every episode seed comes from one of the ranges in `drywall/experiment.py`, and nothing was selected on either test block.

| Use | Seeds |
| --- | --- |
| development (scripted controller checks, release speed limit) | 0 to 49 |
| demonstrations | from 1000 upward until 50 succeed |
| offline dataset | 2000 to 2599 |
| validation (all selection, shift breakdown, matched control) | 5000 to 5049 |
| first test block (`05_evaluate.py`, replayed by 06 for GIFs) | 9000 to 9099 |
| second test block (`07_supplementary.py` only) | 9100 to 9199 |
| training seeds (PyTorch) | 0, 1 and 2 for every learned policy |

## Simplifications and what was cut

One arm stands in for the bimanual robot, and with cameras cut the policy gets the panel and target poses as a perception module would report them, with Gaussian noise in the harder conditions. Suction is a weld that switches on when the pad is seated and can't slip, and the wall fixture is a latch that holds the panel the moment it's released inside tolerance. The success rule checks only the pose at release, which is what the strict success column accounts for. A small MLP trained from scratch stands in for a pretrained vision-language-action model (`docs/design_notes.md` section 9), the demonstrations are synthetic, made from a scripted controller's simulated trajectories that were turned into handheld-style recordings and converted back, and there is no online RL.

## External components

The code uses MuJoCo (physics), Gymnasium (environment interface), PyTorch (networks), NumPy, Matplotlib (figures), Pillow (GIFs) and pytest. It uses no pretrained models and no external robot model, since the arm is built from primitive shapes with link lengths close to a UR5e. The IQL implementation follows the equations of Kostrikov, Nair and Levine (2021, arXiv 2110.06169) and takes no code from an existing implementation, and the handheld demonstration format is modelled on UMI (Chi et al., 2024).

The full write-up is in `report/report.md`, with the design notes in `docs/design_notes.md`, the deployment proposal in `report/deployment_proposal.md` and the GIFs in `media/`.
