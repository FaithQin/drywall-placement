# Design notes

These notes are the long reference behind the report, covering what the code does, the file that does it and the reason for each choice, and every number in them is either a constant in the code or a measurement whose source I name. Results of the experiments are in `report/report.md` and `results/`.

## 1. Task and scene

A single 6-DoF arm with a suction pad picks a drywall panel that lies flat on a rack, turns it 90 degrees to vertical, and places it flush against a wall inside a target region, where a temporary fixture then holds it. The scene is `drywall/assets/scene.xml` and the episode logic is `drywall/env.py`.

World and robot base frames coincide. x points from the robot toward the wall, y to the robot's left and z up. Poses are 4x4 matrices `T_a_b`, the pose of frame b expressed in frame a, so `T_a_c = T_a_b @ T_b_c` (`drywall/transforms.py`).

| Item | Value | Where |
| --- | --- | --- |
| Panel | 0.6 m x 0.4 m x 10 mm box, 2 kg nominal, free body | `scene.xml`, `scene.PANEL_HALF` |
| Panel frame | x along the 0.6 m side, y along the 0.4 m side, z the face normal. The pad attaches to the +z face and the -z face goes against the wall | `scene.xml` |
| Panel start | flat on the rack, centre at (0.28, -0.55) plus a uniform offset of up to 0.06 m per axis, yaw -90 degrees plus up to 0.35 rad | `EnvConfig` |
| Rack | box with its top at z = 0.40 m, 0.64 m x 0.72 m, centred under the panel | `scene.xml` |
| Wall | face toward the robot is the plane x = 0.75 m, 1.2 m wide and 1.8 m tall | `scene.xml` |
| Target | panel centre half a thickness off the wall face, at y = 0 plus up to 0.08 m and z = 0.85 m plus up to 0.06 m. Long side level along world -y, short side up, face normal toward the robot | `env.reset`, `scene.target_rotation` |
| Pedestal | 0.2 m square column, top at z = 0.5 m, arm base on top | `scene.xml` |
| Arm | six revolute joints in UR order (yaw, pitch, pitch, pitch, yaw, roll), upper arm 0.425 m, forearm 0.39 m, two 0.09 m wrist links, 0.06 m pad of radius 45 mm | `scene.xml` |
| Servos | position actuators, kp 4000 and kv 320 with a 150 N m limit on joints 1 to 3, kp 1200 and kv 60 with a 28 N m limit on joints 4 to 6 | `scene.xml` |
| Home pose | tool at about (0.343, -0.432, 0.557) m pointing down, plus a uniform joint offset of up to 0.03 rad per joint at reset | `scene.xml` keyframe, `EnvConfig.arm_joint_noise` |
| Rates | physics 500 Hz (implicit fast integrator), control 10 Hz, 50 substeps per action, 150 steps (15 s) per episode | `scene.py`, `EnvConfig.max_steps` |
| Success | the pad lets go while the panel centre is within 20 mm of the target, its orientation within 5 degrees, and its back face within 5 mm of the wall plane | `EnvConfig.pos_tol`, `rot_tol`, `flush_tol` |

The arm is built from primitive shapes with link lengths close to a UR5e, so the repo depends on no external robot model. The arm links have MuJoCo's `gravcomp="1"`, which cancels their own weight exactly.

## 2. Observation

The policy sees 29 numbers, defined once in `drywall/obs.py` and used both by the environment and by demonstration conversion. Orientations use the 6D representation (the first two columns of the rotation matrix), which has no jumps. The tool pose is in the robot base frame, the panel is given relative to the tool, and the target relative to the panel, so the last two blocks are the placement error the policy has to drive to zero.

| Slice | Entry | Size | Source on a real robot |
| --- | --- | --- | --- |
| 0:3 | tool position in the base frame | 3 | forward kinematics from the joint encoders |
| 3:9 | tool orientation in the base frame, 6D | 6 | forward kinematics from the joint encoders |
| 9:12 | panel position in the tool frame | 3 | panel pose estimate from a wrist or external RGB-D camera |
| 12:18 | panel orientation in the tool frame, 6D | 6 | the same estimate |
| 18:21 | target position in the panel frame | 3 | wall target from a fiducial or a site survey, composed with the panel estimate |
| 21:27 | target orientation in the panel frame, 6D | 6 | the same |
| 27 | suction command from the last step | 1 | state held by the controller |
| 28 | attached flag | 1 | vacuum pressure switch on the pad |

Cameras are cut, so the panel and target poses stand in for a perception module, and to model its error `obs_noise_pos` and `obs_noise_rot` add Gaussian noise to the panel pose estimate. The noise is drawn fresh at every step and touches only the panel estimate, so it shows up in the panel-in-tool block and, because the target is expressed relative to the panel estimate, in the target-in-panel block too. The target itself, the tool pose and the two flags are exact.

The environment also returns quantities that never enter the observation, in `info` and `info["privileged"]`.

| Quantity | Used for in this repo | Available on a real robot? |
| --- | --- | --- |
| noise-free panel and target poses | the success check at release, the progress term of the reward, the error metrics | no, only an estimate |
| panel to wall contact force | the force penalty and the force violation metric | not directly. A wrist force-torque sensor measures the total load on the tool, which includes the panel's weight and inertia |
| contacts between arm, pad, panel and cell | the collision penalty and metric | no, at best inferred from force or vision |
| panel linear and angular velocity | episode summaries only | only as an estimate from the pose stream |
| panel mass | episode summaries only | only if each panel is weighed |
| joint positions and velocities | episode summaries only | yes, from the encoders. I kept them out of the observation because the tool pose already carries what the policy needs and joint angles would tie the policy to one arm |

The reward itself needs the true poses and contact forces, so it exists only in simulation. Section 7 describes how rewards are recomputed for data that has no simulator behind it.

## 3. Action and how it reaches the motors

The action is 7 numbers in [-1, 1] (`EnvConfig`, `env.step`, `drywall/controller.py`). The chain from policy output to motor torque has six stages.

| Stage | What happens | Code |
| --- | --- | --- |
| 1. Policy output | `a[0:3]` translation, `a[3:6]` rotation vector, `a[6]` suction. Values outside the box are clipped | `env.step` |
| 2. Scaling | `dpos = a[0:3] * 0.05 m` and `drot = a[3:6] * 0.15 rad`, both in the tool frame. The limit is per axis, so the largest translation in one step is about 0.087 m along a diagonal | `EnvConfig.max_dpos`, `max_drot` |
| 3. Cartesian target | `T_cmd = T_tool_measured @ make_T(dpos, rotvec_to_mat(drot))`, then the position is clamped to the box from (0.10, -0.85, 0.30) m to (0.76, 0.55, 1.30) m | `cartesian.apply_delta`, `clamp_to_workspace` |
| 4. Inverse kinematics | damped least squares (damping 0.03, up to 40 iterations) started from the measured joint angles, with the change in any joint capped at 0.5 rad per control step so an IK branch flip can't command a large jump | `CartesianController.solve` |
| 5. Joint servos | over the 50 substeps the servo setpoint ramps linearly from the previous joint command to the IK answer, plus a lead of `(kv / kp) * joint velocity` so the servo's damping acts on the velocity error | `CartesianController.track` |
| 6. Gravity and payload | arm links are gravity compensated by MuJoCo. While the vacuum switch reads attached, the controller also applies the joint torque `J^T * m * g` that holds a 2 kg mass at the panel's centre of mass, recomputed every substep | `CartesianController.payload_torque` |

I chose deltas relative to the measured tool pose because the action then depends only on things in the observation. For a horizon of one this coincides with UMI's relative trajectory representation, though this observation also includes the tool pose in the base frame, which UMI's relative proprioception leaves out. Expressing the delta in the tool frame means the same action means the same motion of the pad wherever the arm is. The alternative I considered applies deltas to the previous commanded target, which holds position better under an unmodelled payload but adds a setpoint the policy can't see.

Without the payload setting the arm sagged under the panel, and because each delta is relative to the measured pose, every carrying step achieved less than it commanded. Holding still for 20 steps, a 2 kg panel creeps 55.6 mm without the payload torque and 0.64 mm with it, and a 3 kg panel creeps 28.2 mm with it (`hold_creep` in `tests/test_env.py`). The sag also broke the demonstrations, because labels are the motion that was achieved (section 7), so a cloned policy would under-command by the sag on every step. The controller always uses the nominal 2 kg, never the true mass, so a 1 kg or 3.5 kg panel leaves a residual that the policy has to correct by feedback. `tests/test_env.py` checks the drift with compensation, without it, and with a heavier panel.

On a physical arm, stages 1 to 3 run on the host computer and stages 4 to 6 belong to the arm's own controller. An industrial arm such as a UR5e accepts a Cartesian tool pose target and does its own inverse kinematics, interpolation and joint control at a much higher rate than 10 Hz. Its payload mass and centre of gravity are configuration values, which is what stage 6 models. The host reads the measured tool pose, composes it with the policy's delta and sends the result as the next pose target. My IK and servo ramp stand in for that controller so the simulation behaves like a stiff, position-controlled Cartesian interface. The suction command maps to a vacuum valve and the attached flag to its pressure switch.

## 4. Suction and fixture

Suction and the fixture are weld constraints that the environment switches on and off (`env._attach`, `env._release`, `env._weld_here`).

Attach happens at the end of a step when suction is commanded, the panel is not already held or placed, and the pad is seated. Seated means the pad face is within 8 mm of the panel's front face along its normal, the pad centre is inside the panel outline, and the tool axis is tilted less than 0.15 rad from the face normal. The weld is switched on at the current relative pose, so nothing jumps.

Release happens at the start of a step when suction is commanded off while the panel is held. The environment then checks the true panel pose. If it is within 20 mm, 5 degrees and 5 mm of flush, a second weld latches the panel to the world at its current pose and the episode ends as a success. Anything else is a drop and the episode ends as a failure. The episode also ends at 150 steps without either.

The weld can't slip, has no seal to lose, and holds any load, and the fixture latches instantly wherever release happens inside tolerance, which are both simplifications that section 13 lists.

The success rule checks only the panel pose at the moment of release. It does not require the panel to be touching the wall or to have stopped moving, so a panel let go within 5 mm of flush but short of the wall, or still moving, counts as placed. I left the rule unchanged for the reported runs and measured the gap afterwards with strict success (section 12). The share of successes with no wall contact at release on the first test block is 0.02, 0.08 and 0.09 (nominal, randomized, shifted) for the scripted reference and for IQL, and 0.01, 0.08 and 0.10 for IQL started from BC (`results/table.md`).

## 5. Reward

The reward is computed in `env.step`:

```
r = 5 * (phi_next - phi) + 10 * success - 5 * drop - 0.02
    - 0.01 * mean(a[0:6]^2) - force_penalty - 0.5 * collision
```

Progress `phi` is in [0, 1]. Before the grasp it is `0.25 * (1 - clip(d_grasp / 0.5, 0, 1))`, where `d_grasp` is the distance from the tool to the centre of the panel's front face. While attached it is `0.25 + 0.75 * (0.6 * (1 - clip(e_pos / 1.0, 0, 1)) + 0.4 * (1 - clip(e_rot / pi, 0, 1)))`, with the position and rotation errors to the target. A placed panel has progress 1 and a dropped one 0.

I pay for the change in progress because a reward that paid for closeness every step could be collected by holding the panel near the wall forever. With the difference, hovering at constant progress earns zero and pays the time cost, so the only way to collect the large terms is to finish. Over an undiscounted episode the progress terms add up to the final progress minus the starting progress, whatever path was taken. `test_progress_reward_cannot_be_farmed_by_hovering` checks this. With the discount of 0.99 used in IQL the shaping is not exactly the policy-invariant form `gamma * phi_next - phi`, which slightly favours reaching high progress early, and I judged that harmless here.

`force_penalty = clip((F - 300) / 300, 0, 1)`, where F is the largest panel to wall normal force seen in any substep of the step, with contact points summed within a substep. The penalty stops growing at 1, once the force reaches twice the limit (600 N). The limit of 300 N sits above the scripted controller's successful placements, whose peak force on the first test block has a median of 44 N (90th percentile 57 N) on nominal, 108 N (191 N) on randomized and 146 N (300 N) on shifted (`results/table.md`), and below driving the panel 10 cm into the wall, which `test_ramming_the_panel_into_the_wall_trips_the_force_limit` checks exceeds it. The arm is position controlled with no compliance, so force climbs fast with commanded penetration, and a real system would finish with a force-guarded compliant move (section 13).

The reward has only a small effort term, `0.01 * mean(a[0:6]^2)`, and nothing else for smooth motion, so the tables report the mean step-to-step change in the six motion numbers as a smoothness measure.

`collision` is true if any arm link other than the pad touches the rack, wall, floor, pedestal or panel, if the pad touches the rack, wall or floor, or if the panel touches the floor or pedestal.

## 6. Scripted demonstrator

`drywall/scripted.py` stands in for a person giving demonstrations, and it's memoryless, computing each action from the current 29-number observation, the two configs, two facts about the cell that an installer would know (rack height and a safe carrying height), and values drawn once per episode at reset. I made it memoryless because a feed-forward network sees only the current observation. If the demonstrator kept a hidden phase variable or a timer, the same observation could lead to different actions and cloning would average them. `test_act_keeps_no_state_between_steps` checks it.

The one thing it carries that the observation does not show is the grasp offset, drawn uniformly at reset within 30 mm of the panel centre along each panel axis. Once the panel is held, the offset is visible in the panel-in-tool pose.

The phase is read off the observation at every step.

1. Reach. Move above the grasp point and descend along the panel normal as the lateral and tilt errors shrink (a funnel). Suction turns on when the pad is within 10 mm laterally, 0.1 rad of tilt and 15 mm of height.
2. Lift. While attached, still low and nearly flat, go straight up toward a panel centre height of 0.73 m. The phase ends once the centre passes 0.70 m, which clears the rack even with the panel vertical.
3. Transport. Head for a pre-place pose with the target orientation, 0.13 m off the wall plus 0.10 m per radian of remaining rotation error, so it keeps away from the wall while the panel is still turning.
4. Press. The same funnel closes the gap to the wall as the lateral and rotation errors shrink, moving toward the wall by at most half the remaining gap per step, or 4 mm when that is larger. The goal ends 0.5 mm past the wall face, a light preload, so the panel is in contact.
5. Release. Suction off once the position error is under 10 mm, the rotation error under 2 degrees, and the panel reads at or past the wall face and within 3 mm of flush. An earlier version stopped 1 mm short and released without touching the wall in every default episode.

Its knobs are Gaussian action noise on the six motion numbers, a per-step chance of releasing early, the release tolerances, and a speed factor on the step limit. Demonstrations use noise 0.03 and speed 0.8, on the reasoning that a person demonstrating for a robot is asked to move at speeds it can follow. The reference row in the evaluation uses no noise and full speed.

On the first test block the noise-free reference succeeds in 100 of 100 episodes on nominal and randomized and 56 of 100 on shifted (`results/table.md`). On development seeds 0 to 49 (nominal condition, `scripted.run_episode`), it succeeds in 50 of 50 with no action noise, 50 of 50 with 8 force violations at action noise 0.05, 45 of 50 with 20 force violations and 5 timeouts at 0.1, and 1 of 50 at 0.2, where the other 49 time out. These development-seed counts were measured directly and are not stored in `results/`. The offline sources in section 11 show the same trend on the randomized condition (`results/offline_composition.md`).

## 7. Demonstrations: raw schema and conversion

`drywall/demos.py` defines a raw format that stands in for what a handheld UMI-style device delivers after SLAM, one record per episode. It needs only NumPy, so it would run on recordings from a real device without the simulator installed.

| Field | Shape | Meaning |
| --- | --- | --- |
| `t` | (K,) | timestamps in seconds, about 50 Hz with jitter and dropped frames |
| `T_world_tool` | (K, 4, 4) | gripper pose in the device's own SLAM world frame |
| `gripper_width` | (K,) | continuous width in metres, 0.08 open down to 0.0 closed |
| `T_world_panel` | (K, 4, 4) | object pose seen by the device camera, standing in for its images |
| `T_world_target` | (4, 4) | wall target from a fiducial visible in the demo |
| `success` | bool | task outcome |
| `episode_id` | int | episode boundary |

`validate_raw` checks shapes, finite values, increasing timestamps and that every rotation block is orthonormal. `save_raw` writes one `.npz` that loads without pickle.

The demonstrations are synthetic, since `scripts/01_collect_demos.py` runs the scripted demonstrator on the nominal condition, from seed 1000 upward, with the simulator recording a 50 Hz pose trace, and keeps the first 50 successful episodes. Failed episodes are discarded and counted in `results/demo_conversion.json`. `demos.synthesize_raw` then makes each trace look like device output by resampling it at 50 Hz with up to 2 ms of timing jitter and a 2 percent chance of a dropped sample, adding 0.5 mm and 0.002 rad of noise to every recorded pose, turning the demonstrator's suction command into a width signal that starts a 0.15 s ramp at the moment the command switches and carries 1 mm of noise, and expressing every pose in a random world frame (any yaw, up to 0.05 rad of tilt, up to 3 m of offset).

`demos.convert_episode` turns a raw record back into robot data in six steps.

1. Frame alignment. `T_base_world = T_base_target @ inv(T_world_target)`. The wall target is the landmark the recording and the robot cell share.
2. Temporal resampling onto a 10 Hz grid. Positions are interpolated linearly and orientations by slerp, computed by scaling the rotation vector of the relative rotation between neighbouring samples.
3. Relative actions. `action_t` is the tool-frame motion from the pose at t to the pose at t + 0.1 s, divided by 0.05 m and 0.15 rad. The labels are the motion that was achieved, because a handheld demo has no commands.
4. Gripper mapping. Suction is +1 if the width at the end of the step is under 0.04 m and -1 otherwise. The attached flag in the observation uses the same threshold at the start of the step, so in converted demonstrations it means the hand is closed. The simulator's vacuum switch only reads attached once the pad is seated, so in some demonstrations the converted flag leads the switch by one step. The count is not recorded in `results/demo_conversion.json`.
5. Limits. Tool positions are clamped to the workspace box before the labels are computed, so labels describe motion the robot can make, and each label is clipped to [-1, 1]. A step counts as touched if a position was clamped or a label was more than 5 percent outside the box. An episode with more than 10 percent of its steps touched is dropped.
6. Observations are rebuilt from the resampled poses with the environment's own layout.

On synthetic data, conversion recovers the tool path within 3 mm and 0.01 rad over 5 seeds (`test_synthesis_with_noise_recovers_the_trace_within_a_few_millimetres`). All 50 reported demonstrations converted with no step clipped or clamped (`results/demo_conversion.json`). Replaying the converted labels open loop places the panel, which `test_converted_demos_replay_open_loop_and_place_the_panel` checks on 10 demonstration seeds. An earlier version closed the synthetic hand when the attached flag flipped, which is an effect of the grasp, so every suction label lagged the decision by one step and the replay failed. The width now follows the suction command (`test_converted_suction_label_equals_the_command_on_every_step`). Conversion does not depend on the world frame the recording was made in (`test_conversion_does_not_depend_on_the_world_frame`). Achieved-motion labels from the simulator, replayed open loop, reach the same grasp within 15 mm and attach on 10 of 10 seeds (`test_achieved_motion_labels_replay_to_the_same_grasp`).

For offline RL the converted demonstrations also need rewards. `drywall/relabel.py` recomputes every term of the reward from the observation, the action and the episode ending, except the force and collision penalties, which need sensors a handheld device lacks and are taken as zero. On a simulated episode with no collision, no force violation and no observation noise, the recomputed reward matches the simulator step by step (`test_recomputed_reward_matches_the_simulator_on_every_step`). The result is `data/demos_relabelled.npz`, whose last step of each episode is marked as a terminal success.

All transitions (simulated or relabelled) share one format, `TransitionDataset` in `drywall/data.py`, stored as one `.npz` with plain arrays and the metadata as a JSON string.

| Field | Shape | Meaning |
| --- | --- | --- |
| `obs` | (N, 29) float32 | observation at step t |
| `actions` | (N, 7) float32 | normalised action actually sent, after any exploration noise and clipping |
| `rewards` | (N,) float32 | reward for the step |
| `next_obs` | (N, 29) float32 | observation at t + 1 |
| `terminated` | (N,) bool | success or drop, the value after this step is zero |
| `truncated` | (N,) bool | the step limit cut the episode, the value after this step still counts |
| `episode_id`, `step` | (N,) int32 | episode index and step within it |
| `episode_success` | (E,) bool | outcome per episode |
| `meta` | JSON | source policy, seeds, config and per-episode summary |

## 8. Assumptions behind treating synthetic trajectories as UMI demonstrations

The conversion is only valid under assumptions that the synthetic demonstrations satisfy by construction and that real ones would have to be checked against.

1. The handheld tool is geometrically the robot's tool, so a recorded pad pose is a pose the robot's pad can take. UMI makes the same assumption by giving the handheld device the robot's gripper.
2. The wall target is visible during the demonstration and its pose in the robot cell is known, so it can be used as the one landmark shared by the recording and the cell.
3. The recorded panel pose stream is what a perception module would extract from the device's camera images. I skip the perception step itself.
4. The robot can reproduce the motion the person achieved, which is why labels are achieved motion and why the payload setting in section 3 mattered, since without it commanded and achieved motion differed by the sag.
5. The person stayed inside the robot's workspace and moved no faster than it can follow. The demonstrations run at 80 percent of the step limit, and the conversion clamps, clips, counts and drops episodes that break this.
6. A closed hand means suction is on, and the hand closes when the person decides to grasp. The width threshold is the only gripper information used.
7. The streams are synchronised. The synthetic data has timing jitter but no latency offset between pose and width, so a real device would need its stream latencies measured and compensated.
8. There is no embodiment gap. The trajectories come from the robot's own motion in simulation, so every one of them is kinematically feasible for this arm, and the demonstrator's strategy is a single consistent one. A person would approach differently from episode to episode and might hold the panel in ways this arm cannot.
9. Only successful demonstrations are kept, so the demonstrations alone contain no failures for offline RL to learn from.

## 9. Carrying the data and training interface over to a pretrained vision-language-action model

The small MLP trained from scratch stands in for a pretrained vision-language-action model, and fine-tuning such a model would keep some parts of the pipeline and change others.

| Part | Stays | Changes |
| --- | --- | --- |
| Episode schema | the raw demonstration format, the conversion steps and `TransitionDataset`, with episode ids, steps, terminated and truncated | each step also stores camera images and a language instruction such as "place the panel on the marked region" |
| Inputs | proprioception (tool pose, suction state, attached flag) | images and the instruction replace the panel and target pose estimates, so the model does its own perception |
| Actions | relative end-effector deltas in the tool frame, normalised by the action limits, plus the suction channel | the model predicts a chunk of the next several actions, and the robot executes part of it before predicting again |
| Normalisation | observation statistics fitted once on the training data and saved with the policy, and actions scaled by the fixed action limits | the same per-dimension statistics, applied to every step of a chunk |
| Behaviour cloning | regression of recorded actions from observations | the loss is the pretrained model's own action loss over chunks, starting from pretrained weights with a low learning rate so it keeps what it knew |
| Offline RL step | the weighted regression of IQL: critics trained on the same transitions give each sample a weight `exp(beta * (Q - V))`, and the policy loss is the weighted imitation loss | the weight multiplies the pretrained model's per-sample loss. The critics could stay small networks on proprioception and pose features, or read the model's embeddings |

Keeping the policy update a weighted imitation loss means it needs nothing from the policy except a per-sample loss, so a large pretrained model can be trained with it without sampling from the model inside training.

## 10. Network, losses and training settings

Every learned policy is the same network (`drywall/nets.py`), an MLP with two hidden layers of 256 that outputs six motion numbers through tanh and one suction logit. Observations are standardised with statistics fitted once on the training data.

The relative panel and target positions span about a metre over the data, so after standardisation an error of a few millimetres is a few hundredths of a standard deviation, while the release decision turns on a sub-millimetre sign change. With `MULTISCALE = True` the network sees the standardised observation plus the panel-in-tool and target-in-panel positions through `tanh(p / 0.05)` and `tanh(p / 0.005)` and the target rotation error (rot6d minus identity) through `tanh(r / 0.05)`, so each observation reaches it at three scales. These 18 extra inputs are fixed functions with no parameters, and the critics see the same inputs (`test_multiscale_features_resolve_a_two_millimetre_gap`).

Letting go of a held panel is one label per episode, so for the release weight the cross-entropy of steps that are attached in the observation and labelled suction off is multiplied by the ratio of held steps to release steps in the converted demonstrations, capped at 30. The ratio hit the cap, so the weight is 30 (`results/bc_selection.md`).

| Setting | Value | How it was chosen |
| --- | --- | --- |
| BC learning rate | 3e-4 (AdamW, weight decay 1e-4, batch 256, 20000 steps) | `02_train_bc.py --select`: 1e-3 against 3e-4 on the plain variant, all 50 demonstrations, training seed 0, by held-out demonstration loss only (`results/bc_selection.md`) |
| BC early stopping | weights with the lowest loss on a tenth of the episodes, split by whole episode: 5 of 50 demonstrations (1 of 10, 2 of 20). `BCConfig(select_best=False)` keeps the final weights instead | fixed for every reported BC checkpoint, later checked against final weights (below) |
| BC variant (release weight and multi-scale inputs) | both on | `02_train_bc.py --ladder`: rollouts on 50 nominal validation seeds, training seed 0 only, which later proved the strongest of the three BC seeds. Plain 0 of 50, with release weight 0 of 50, with both 47 of 50 |
| IQL reward scale | 1 | `04_train_iql.py --diagnose 1.0,0.1 --steps 10000`, no rollouts: at 0.1, 99 percent of policy weights sit within 0.5 of one, so IQL would reduce to BC (`results/iql_reward_scale.md`) |
| IQL expectile and beta | 0.9 and 3 | `04_train_iql.py --select`: grid of expectile 0.7 or 0.9 and beta 1, 3 or 10, training seed 0, rollouts on 50 randomized validation seeds, by most successes, then fewer force violations, then smaller beta (`results/iql_selection.md`). Because successes come first, expectile 0.9 and beta 3 (50 of 50, force violations 0.24) won over expectile 0.7 and beta 3 (49 of 50, 0.12), and the force tie-break only separated it from expectile 0.7 and beta 10 (50 of 50, 0.66) |
| IQL other | Adam at 3e-4 for V, Q and the policy, batch 256, discount 0.99, target update 0.005, weight cap 100, 50000 steps, final weights, same release weight and inputs as BC | fixed |

The chosen values are constants in `drywall/experiment.py` (`BC_LR`, `USE_RELEASE_WEIGHT`, `MULTISCALE`, `IQL_SETTINGS`). Both the BC ladder and the IQL grid selected models by simulator rollouts on validation seeds, and IQL got more selection effort than BC.

The recipes differ between the BC runs and IQL. `train_bc` uses AdamW with weight decay, 20000 steps, early stopping on held-out episodes and a normaliser fitted on the training split. `train_iql` uses Adam without weight decay, 50000 steps, all the data, the final weights and a normaliser fitted on all of it. The matched control, `bc_matched` (`07_supplementary.py --matched`), is `train_iql` at beta 0, where every weight is 1, so it differs from IQL only in the advantage weighting (`test_policy_loss_with_beta_zero_matches_bc_with_release_weight_and_multiscale`).

The held-out loss that picks each BC checkpoint is the motion error plus the suction cross-entropy with release steps weighted by 30, and the suction part dominates it. For BC from 50 demonstrations it is 88 to 92 percent of the loss at the kept step and 98 to 100 percent at step 20000, while the motion error barely moves (0.0065 to 0.0077 at the kept step, 0.0062 to 0.0078 at the end, `results/bc_final_weights.md`). So the rule picked the step where the release output was best calibrated on 5 episodes and said little about the motion. `07_supplementary.py --bc-final` retrains BC and filtered offline BC with `select_best=False`, and each run retraced the reported run's validation loss at all 400 checks, so they are the same runs with a different step kept. On validation seeds 5000 to 5049 BC from 50 demonstrations moves from 0.56 to 0.68 success, 0.47 to 0.61 clean and 0.42 to 0.59 strict on nominal, with per-seed success going from 0.94, 0.34 and 0.40 to 0.68, 0.54 and 0.82. On randomized it moves from 0.65 to 0.68 success and on shifted from 0.20 to 0.19. The test-block BC numbers in the report are the early-stopped checkpoints, and nothing in this check touched a test block.

The controls for what the reward adds ran on validation seeds unless the table names a test block (`results/matched_control.md`, `results/bc_final_weights.md`, `results/table.md`).

| Control | Data | Nominal / randomized / shifted success | What it isolates |
| --- | --- | --- | --- |
| `bc_matched` | all offline data, IQL's code at beta 0 | 0.15 / 0.19 / 0.05 | the advantage weighting, with every other part of IQL's recipe equal |
| `bc_offline_success_final` | the successful offline episodes, BC with final weights | 0.43 / 0.58 / 0.31 | filtering to good episodes without a reward |
| `iql` | all offline data | 0.87 / 0.98 / 0.56 | the reference for both, optimistic on randomized where its settings were chosen |
| `bc_offline` (first test block) | all offline data, BC with early stopping | 0 of 900 | not retrained with final weights, so its zero may partly come from the stopping rule |

Filtering to successful episodes covers 39 to 51 percent of the gap between the matched control and IQL, so the weighting does more than filtering alone. Against BC with final weights, IQL leads on success in every condition with intervals that don't overlap (0.87, 0.98 and 0.56 against 0.68, 0.68 and 0.19), while its nominal clean and strict leads (0.72 against 0.61, 0.68 against 0.59) fall within the intervals. BC learns from 2,067 demonstration transitions and IQL from 46,308 offline transitions (`results/demo_conversion.json`, `results/offline_composition.md`).

## 11. Offline and online RL here

Offline RL learns from a fixed dataset collected beforehand, with no new interaction during training. Online RL collects its own data with the policy it is learning, so it explores, and this repo does only offline RL. `drywall/iql.py` reads stored transitions and nothing else, and `test_iql_never_touches_the_simulator` checks that importing it loads neither MuJoCo, Gymnasium nor the environment and that the training function takes no environment. The dataset, `data/offline.npz`, is collected once by fixed policies (`scripts/03_collect_offline.py`) on offline seeds 2000 to 2599 in the randomized condition.

| Source | Episodes | Behaviour |
| --- | --- | --- |
| `scripted_noise_0.05` | 150 | scripted demonstrator with mild action noise |
| `scripted_noise_0.12` | 150 | scripted demonstrator with heavy action noise |
| `scripted_early_release` | 100 | scripted demonstrator with a 2 percent per-step chance of letting go while carrying and release tolerances at the task's own limits |
| `bc_seed0_explore_0.1` | 200 | the seed-0 BC policy with Gaussian exploration noise of 0.1 |

The mix gives the data successes, drops, near misses and force violations, so the critics see both good and bad outcomes. IQL suits this because it never evaluates its critics at actions outside the dataset. The value function is fitted by expectile regression to the critics' values of the dataset actions, and the policy is fitted by advantage-weighted regression onto dataset actions, so no step can exploit an overestimated value at an action nobody tried.

I chose offline RL because it matches what a deployment has, which is logs and demonstrations collected beforehand, and because online RL on a real robot means exploring with real panels against a real wall. The simulator would allow online RL, and I did not run it.

Model selection does interact with the simulator outside training. The BC ladder and the IQL grid each run candidates for 50 episodes on validation seeds, which a real deployment would do in a site simulation or on held-out demonstrations.

## 12. Evaluation protocol and seed split

Every episode starts from a seed in one of these ranges, and the ranges never overlap (`drywall/experiment.py`, `test_seed_ranges_never_overlap`).

| Use | Seeds |
| --- | --- |
| development: scripted controller checks and the release speed limit | 0 to 49 |
| demonstrations | 1000 upward, the first 50 successes kept |
| offline dataset | 2000 to 2599 (range reserved to 4999) |
| validation: every selection, the shift breakdown and the matched control | 5000 to 5049 |
| first test block, `05_evaluate.py` | 9000 to 9099 |
| second test block, `07_supplementary.py` | 9100 to 9199 |
| training seeds for every learned policy (PyTorch initialisation, batching and the BC validation split) | 0, 1, 2 |

`check_split` refuses a test seed unless the caller names that block's split. `05_evaluate.py` runs the first block and with `--replay` reruns its recorded episodes exactly. `06_make_figures.py` replays recorded first-block episodes to make the GIFs and checks each replay against its record. `07_supplementary.py` runs the second block and with `--replay` reruns it exactly. Nothing was selected from either test block.

The three conditions are defined in `experiment.py`.

| Condition | Panel position and yaw | Target | Mass | Observation noise | Role |
| --- | --- | --- | --- | --- | --- |
| nominal | plus up to 0.06 m, 0.35 rad | plus up to 0.08 m, 0.06 m | 2 kg | none | the demonstration distribution |
| randomized | as nominal | as nominal | 1 to 3 kg | 2 mm, 0.005 rad | the offline data distribution |
| shifted | plus up to 0.09 m, 0.5 rad | plus up to 0.12 m, 0.09 m | 3 to 3.5 kg | 4 mm, 0.01 rad | outside both |

The first test block runs the scripted demonstrator without noise as a reference, which the learned policies pass under shift, BC on all 50 demonstrations and on the first 10 and first 20, IQL on the offline data, plain BC on all the offline data, and IQL on the offline data plus the relabelled demonstrations with its policy started from the BC weights of the same training seed. Each learned policy has three training seeds and runs the same 100 test seeds in each condition, which makes 300 episodes per learned policy and condition and 100 for the scripted reference. The second block, added after the main results, runs BC on the successful offline episodes only together with BC, IQL and IQL from BC. The matched control runs on validation seeds with IQL and plain offline BC, where the IQL row is optimistic because its settings were chosen there. A per-factor breakdown (heavy panel, noisy estimates, wide poses, one at a time on top of nominal) also runs on validation seeds as diagnosis only.

For each policy and condition `drywall/evaluate.py` reports three success measures with 95 percent Wilson intervals and per-seed rates, final position and rotation error over successes, collision and force violation rates, peak force over successes, mean steps over successes, the share of successes with no wall contact at release, the median release speed, the mean action change, and a count of each failure type.

- Success is the environment's rule.
- Clean success is a success with no force violation and no collision in the episode.
- Strict success is a clean success whose panel was touching the wall during the step before release and moving slower than `RELEASE_SPEED_LIMIT` (0.1 m/s) at the end of it. The limit is set above the fastest release of the noise-free scripted controller on development seeds 0 to 49, 0.059 m/s according to the comment in `experiment.py`. Strict success was added after the main results. Contact, release speed and action change were not logged in the first run, so the recorded test episodes were replayed exactly with `--replay`, every replay matched its record in success, steps, final position error and failure type, and the tables were rebuilt with `05_evaluate.py --from-recorded`. Nothing was selected from it.

Failure types are no grasp, dropped in transit, dropped at the wall (released within 0.10 m of the target), timeout while holding, and timeout other. Timeout other cannot occur in this environment, because a release always ends the episode as a success or a drop, so an episode that times out after grasping is still holding. It is kept as a column only so the table is complete.

Pooling three training seeds into one Wilson interval treats 300 episodes as independent, which understates the variation from training, so the per-seed rates are reported beside it, and three training seeds is too few to estimate that variation well. The nominal validation seeds were used both as a sanity check and to choose the BC variant. The conditions are simulated, so the numbers measure behaviour in this simulation and say nothing direct about a real cell.

## 13. Limitations of the simulation

- The panel is a rigid box. A real sheet is about 1.2 m x 2.4 m, weighs over 20 kg, bends between grasp points, and can crumble at the edges.
- Suction is a weld. It can't slip, peel or lose its seal, and it holds any load at any angle.
- The fixture is a latch that holds the panel the instant it is released inside tolerance. Nothing on a site holds a panel until it is fastened.
- The success rule does not require wall contact or a settled panel at release. The strict success measure closes that gap in evaluation, but the policies were trained under the looser rule.
- The arm is stiff and position controlled with no compliance, so wall force rises fast with commanded penetration. A real system would finish with a force-guarded compliant move.
- Contact is MuJoCo's soft contact model with one friction setting. Forces at the wall are a property of that model and its parameters as much as of the motion.
- Gravity compensation of the arm links is exact and the payload compensation knows the panel's centre of mass, so only the panel's mass error is left for feedback to correct.
- The wall is a perfect plane at a known position, and the target is known exactly. Real studs are out of plumb and the target comes from a survey.
- Perception is a pose with white Gaussian noise drawn fresh every step. Real pose estimates have biases that persist, outliers, latency and occlusion when the panel blocks the camera.
- There is no latency anywhere. The action computed from an observation is applied immediately.
- Collision is a penalty in the reward and a flag in the metrics, and nothing stops the episode when the arm hits something.
- The robot is a single arm with link lengths close to a UR5e and joint torque limits of its size. The real task is bimanual on a larger platform.

## 14. Guide to `results/`

| File | Contents |
| --- | --- |
| `table.md`, `eval.csv`, `summary.json` | first test block: every policy and condition with success, clean and strict rates and intervals, per-seed rates, errors, contact and speed at release, action change, collision, force violations, peak force and steps |
| `failures.md` | first test block: failure type counts per policy and condition |
| `eval_episodes.json` | every first-block episode summary, used for replays and figures |
| `supplementary.md`, `supplementary_episodes.json` | second test block: BC on the successful offline episodes, with BC, IQL and IQL from BC |
| `matched_control.md`, `matched_control_episodes.json` | validation seeds: the matched control against IQL and plain offline BC |
| `shift_factors.md`, `shift_factors_episodes.json` | validation seeds: each shift factor alone, for the scripted reference, BC, IQL and IQL from BC |
| `bc_selection.md` | BC learning rate comparison, the release weight, and the variant ladder |
| `bc_final_weights.md`, `bc_final_weights_episodes.json` | validation seeds: BC and filtered offline BC with final weights against the reported checkpoints and IQL, and the held-out loss split into motion and suction at the kept and final steps |
| `iql_reward_scale.md`, `iql_selection.md`, `iql_selection.json` | the reward scale diagnostic and the IQL grid on validation seeds |
| `offline_composition.md` | episodes, transitions, success rate and return of each offline source |
| `demo_conversion.json` | demonstration attempts, conversion counts and the relabelled dataset summary |
| `success_rates.png`, `clean_success_rates.png`, `strict_success_rates.png` | first-block rates by policy and condition with Wilson intervals (the strict figure also marks each training seed) |
| `training_curves.png`, `*_history_seed*.json` | BC validation loss and IQL value and weight curves |
| `logs/` | run logs, which the repository does not include |
