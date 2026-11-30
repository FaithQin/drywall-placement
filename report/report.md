---
title: "Drywall panel placement from demonstrations and offline RL"
---

## 1 System and design decisions

A simulated 6-DoF arm (primitive shapes, UR5e-like link lengths, MuJoCo at 500 Hz, control at 10 Hz) picks a 0.6 m x 0.4 m x 10 mm, 2 kg panel off a rack with a suction pad, turns it upright and presses it against a wall. If the panel is within 20 mm and 5 degrees of the target and within 5 mm of flush when the pad lets go, the episode is a success and a fixture latches the panel, and any other release is a drop. The rule checks only the pose at release and doesn't require wall contact or a settled panel, so a panel let go just short of the wall, or while still moving, can count as placed. I left the rule unchanged and measured that gap with a strict success column (section 4). Design detail and file references are in `docs/design_notes.md`.

The policy observes 29 numbers that a deployed robot also has, which are the tool pose in the base frame from forward kinematics, the panel pose relative to the tool from a camera estimate, the wall target relative to the panel from a fiducial, the last suction command and the vacuum switch. Contact force, collisions, panel velocity, mass and noise-free poses stay in simulation, and perception error is Gaussian noise on the panel estimate. The action is a tool-frame translation of up to 5 cm and rotation of up to 0.15 rad per axis, applied to the measured tool pose, plus a suction bit. The resulting Cartesian target goes through inverse kinematics to position servos, the way a physical arm's Cartesian pose interface is used, and for a horizon of one this matches UMI's relative trajectory, though this observation also includes the base-frame tool pose that UMI's relative proprioception leaves out. While the vacuum switch reads attached, the controller adds the joint torque for a nominal 2 kg payload, because without it a held panel creeps 55.6 mm in 20 steps (0.64 mm with it).

The reward is the change in a progress measure plus a success bonus, minus penalties for drops, time, collisions, wall force above 300 N and a small effort term, and since only the change in progress counts, hovering earns nothing. Beyond that effort term nothing rewards smooth motion, so the tables report the mean step-to-step action change as a smoothness measure.

## 2 Demonstrations and behaviour cloning

A memoryless scripted controller stands in for the demonstrator. Each simulated trace becomes a UMI-style recording (poses in an arbitrary SLAM frame at about 50 Hz with jitter and dropped frames, a gripper width that follows the demonstrator's suction decision with a 0.15 s ramp, and a wall fiducial). Converting it back aligns frames through the wall target, resamples to 10 Hz, labels the achieved motion, thresholds the width for suction and clips to the robot's limits, and all 50 demonstrations converted with no step clipped. Treating them as UMI demonstrations assumes the handheld tool is the robot's tool, the wall target is visible in both, the panel pose stands for processed images and the person stayed within the robot's reach and speed, and because these are the robot's own trajectories the embodiment gap is zero by construction.

BC fits an MLP (two layers of 256) with squared error on motion and cross-entropy on suction. Release is one label in about 40 per episode, so its loss is weighted by the held-to-release ratio, capped at 30, and the network also sees the relative positions through tanh at 5 cm and 5 mm scales, because after standardisation a few millimetres is too small to resolve. The learning rate (3e-4) was chosen by held-out demonstration loss on the plain variant, and the variant by rollouts on 50 nominal validation seeds with training seed 0 only, which later proved the strongest of the three seeds. Early stopping holds out a tenth of the demonstrations, which is 5 of 50 episodes.

## 3 Offline RL

Offline RL learns from a fixed dataset with no interaction during training, while online RL collects its own experience as it learns, and I did only the offline kind because a deployment has logs and demonstrations and exploring on a real robot means driving panels into a wall. The dataset has 600 episodes (46308 transitions, 56 percent successful) on the randomized condition from four sources, which are the scripted controller with mild noise, with heavy noise and with early releases, and the seed-0 BC policy with exploration noise. Since that BC policy learned from the demonstrations, IQL isn't independent of them.

IQL follows Kostrikov et al. (2021), fitting V by expectile regression on dataset actions and twin Q networks toward r + 0.99 V(s'), and regressing the policy onto dataset actions weighted by exp(beta (Q - V)), capped at 100, with BC's release weight and inputs, so no step evaluates Q at an action outside the data. On a one-step bandit BC outputs -0.011 and IQL 0.455, against 0.453 worked out by hand. A weight diagnostic without rollouts kept the reward scale at 1, and a 6-point grid scored by rollouts on 50 randomized validation seeds chose expectile 0.9 and beta 3, which means IQL got more selection effort than BC. The combined policy runs IQL on the offline data plus the demonstrations, starting from BC, with demonstration rewards recomputed from observations without force or collision terms.

Moving to a pretrained vision-language-action model would keep the episode schema, relative end-effector actions, normalisation and the weighted loss, while the model would take images and an instruction in place of poses, predict action chunks and train at a low learning rate, with the IQL weights multiplying its own action loss.

## 4 Results

Each policy ran the same 100 test seeds (9000 to 9099) in each of three conditions, nominal (the demonstration distribution), randomized (1 to 3 kg, estimate noise 2 mm and 0.005 rad, the offline data distribution) and shifted (wider poses, 3 to 3.5 kg, doubled noise), and the learned policies have three training seeds each (300 episodes per cell). Clean success also excludes force violations and collisions, and strict success is a clean success where the panel was touching the wall on the step before release and moving slower than 0.1 m/s. Strict success was added after the main evaluation by replaying the recorded test episodes exactly, every replay matched its record, and nothing was selected from it or from any test block.

| policy | nominal | randomized | shifted | per-seed success, nominal |
| --- | --- | --- | --- | --- |
| scripted reference | 1.00 / 1.00 / 0.98 | 1.00 / 1.00 / 0.91 | 0.56 / 0.50 / 0.42 | (no training seed) |
| BC, 10 demos | 0.14 / 0.09 / 0.07 | 0.17 / 0.06 / 0.04 | 0.03 / 0.01 / 0.01 | 0.34, 0.01, 0.06 |
| BC, 20 demos | 0.27 / 0.19 / 0.17 | 0.32 / 0.16 / 0.12 | 0.08 / 0.03 / 0.02 | 0.43, 0.14, 0.25 |
| BC, 50 demos | 0.49 / 0.33 / 0.29 | 0.58 / 0.34 / 0.28 | 0.20 / 0.12 / 0.08 | 0.90, 0.27, 0.31 |
| IQL | 0.90 / 0.74 / 0.71 | 0.95 / 0.81 / 0.72 | 0.61 / 0.53 / 0.41 | 0.92, 0.77, 1.00 |
| IQL from BC | 0.97 / 0.63 / 0.61 | 1.00 / 0.67 / 0.58 | 0.71 / 0.53 / 0.40 | 0.98, 0.94, 0.99 |
| BC, all offline data | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00, 0.00, 0.00 |
| matched BC (validation seeds) | 0.15 / 0.11 / 0.10 | 0.19 / 0.11 / 0.10 | 0.05 / 0.04 / 0.01 | 0.18, 0.02, 0.26 |
| BC, successful offline (block 2) | 0.17 / 0.17 / 0.14 | 0.33 / 0.31 / 0.27 | 0.15 / 0.15 / 0.10 | 0.18, 0.09, 0.25 |

Table: Success / clean / strict rate, training seeds pooled. Wilson intervals are within 0.06 of each pooled rate (0.10 for the scripted 100 episodes) and understate the spread between seeds. Full tables in `results/table.md`, `results/matched_control.md` and `results/supplementary.md`.

![Strict success with 95 percent Wilson intervals, bars pooled over training seeds and markers for each seed (`results/strict_success_rates.png`).](../results/strict_success_rates.png){width=78%}

IQL trained on the offline data beats BC trained on the 50 demonstrations on every measure and condition (nominal 0.90, 0.74, 0.71 against 0.49, 0.33, 0.29), though BC's seeds span 0.27 to 0.90 and its seed 0 matches IQL on raw nominal success. The data doesn't show that starting from BC helps. IQL from BC is ahead on raw success only within seed noise (IQL's seeds span 0.77 to 1.00 on nominal), while IQL from scratch is ahead on clean and strict success on nominal and randomized (strict 0.71 and 0.72 against 0.61 and 0.58) and the two are level under shift (0.41 and 0.40). The second block gives the same strict order on nominal and randomized (0.64 and 0.72 against 0.61 and 0.65) and the same tie under shift (0.36 and 0.38).

Plain BC on all the offline data scored 0 of 900 on the first test block, but its recipe differs from IQL's (AdamW with weight decay, 20000 steps and early stopping on held-out episodes, against Adam, 50000 steps and final weights). The matched control removes those differences by running IQL's own code at beta 0, and on validation seeds it reaches 0.15, 0.19 and 0.05 against IQL's 0.87, 0.98 and 0.56 (optimistic for IQL, whose settings were chosen on these seeds). BC on the 337 successful offline episodes reaches 0.17, 0.33 and 0.15 on the second block against IQL's 0.87, 0.95 and 0.58. With the recipe matched most of IQL's margin remains, so the advantage weighting accounts for most of it.

The share of successes with no wall contact at release is 0.02, 0.08 and 0.09 by condition for the scripted reference and for IQL, and 0.01, 0.08 and 0.10 for IQL from BC, and the strict column excludes those successes.

## 5 Failure analysis

On validation seeds before the test pass, the converted demonstrations first failed when replayed open loop, because the synthetic hand closed when the vacuum switch flipped, which is an effect of the grasp, so suction labels lagged the decision by a step. Driving the width from the suction command fixed it (a test now checks the replay). The cloned policy then carried the panel but never let go, with plain BC placing 0 of 50 (49 timeouts holding), BC with the release weight 0 of 50 (38 drops at the wall) and BC with multi-scale inputs as well 47 of 50.

On the test seeds BC from 50 demonstrations most often misses the grasp on nominal (73 of 152 failures) and drops the panel at the wall on randomized and shifted (74 and 90). IQL most often misses the grasp in every condition (25, 7 and 66), with drops at the wall second under shift (43). IQL from BC fails 9 times on nominal, never on randomized and 88 times under shift (47 missed grasps, 35 drops at the wall).

The learned policies push the panel into the wall harder than the scripted reference. Force violations happen in 0.16, 0.14 and 0.08 of episodes for IQL and 0.34, 0.33 and 0.19 for IQL from BC, against 0, 0 and 0.07 for the reference, and the median peak force on nominal successes is 162 N and 203 N against 44 N.

Under shift the IQL policies pass the scripted reference on raw success (0.61 and 0.71 against 0.56, IQL's within the reference's interval) and match it on clean success. A one-factor breakdown on validation seeds shows that this happens only through estimate noise, since the reference places 49 of 50 with the heavy panel alone and 50 of 50 with wide poses alone, above every learned policy, but only 26 of 50 with noisy estimates alone, against 122 and 124 of 150 for the IQL policies. In the reference's missed grasps the pad is never within the 8 mm attach gap when suction is checked and the suction command switches 24 to 40 times per episode, and my hypothesis, which I haven't tested, is that its funnel turns millimetres of estimate noise into centimetre jumps in standoff. The failure GIF shows seed-0 BC under shift releasing 20.6 mm from the target, just outside tolerance, after a 777 N peak.

## 6 Deployment

The simulation assumes a rigid board on a weld that can't slip, an exactly known wall target, perfect timing and a fixture that holds on release, and a real site breaks all four. The plan in `report/deployment_proposal.md` keeps the policy's 10 Hz Cartesian interface with protection below it that the policy can't override. Because the learned policies exceed 300 N in 8 to 58 percent of episodes depending on policy and condition, and up to a tenth of their successes release without wall contact, the last 30 mm would be a guarded move that stops at 20 N, holds a 30 N preload in impedance mode and stops hard at 80 N. Release would then wait for a contact and settle check, with suction on until the hold is confirmed. In the field the steps run from a site survey and site simulation through 20 demonstrations, BC fine-tuning at a low learning rate and IQL in the site simulation to staged validation, which goes from free-space dry runs up to real panels at half speed with a person on the stop.

## 7 Limits, cuts and next steps

The success rule doesn't require contact or a settled panel, and I measured that gap without retraining any policy under a stricter rule. The study covers one task with simulated demonstrations and three training seeds, with pooled intervals that understate the spread between seeds. IQL got more selection effort than BC, both the BC ladder and the IQL grid selected models with simulator rollouts on validation seeds, and the nominal validation seeds were used both as a sanity check and to choose the BC variant. One offline source is a BC policy, the relabelled demonstrations carry no force or collision penalty, and I cut the second arm, cameras, a deformable panel, suction slip and online RL.

First I'd tighten the success rule in the environment to require wall contact and a settled panel, and retrain every policy under it. Then I'd raise the force penalty, add compliance to the final approach, and give the grasp and release decisions a contact signal or a filtered pose estimate, since missed grasps and out-of-tolerance releases under noise are the failures that remain.
