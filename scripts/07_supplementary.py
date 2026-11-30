"""Three supplementary analyses, run after the main results.

1. The control for offline RL: behaviour cloning on the successful offline
   episodes only (bc_offline_success), trained for every training seed with
   the same variant and learning rate as every other BC model. It is evaluated
   together with the existing bc, iql and bc_iql checkpoints on a second block
   of held-out seeds, TEST2_SEEDS, in all three conditions, in one pass. The
   block is used by this script only, once, and nothing is chosen on it.
2. Which part of the shift does what: the scripted controller and the existing
   bc, iql and bc_iql checkpoints on three single-factor conditions built from
   nominal (heavy panel, noisy estimates, wide poses), on validation seeds.
3. A matched control for "does the reward matter": bc_matched is the IQL
   training code with beta = 0 on the same offline dataset, with the same step
   count, optimiser, network and final-step weights as the iql runs. At
   beta = 0 every advantage weight is 1, so it is behaviour cloning under
   exactly IQL's recipe, and the weighting is the only difference from iql. It
   is trained for every training seed and evaluated with the existing iql and
   bc_offline checkpoints on the validation seeds in all three conditions.

Writes checkpoints/bc_offline_success_seed{k}.pt, checkpoints/bc_matched_seed{k}.pt
and their histories, results/supplementary.md, results/supplementary_episodes.json,
results/shift_factors.md, results/shift_factors_episodes.json,
results/matched_control.md and results/matched_control_episodes.json.

With --bc-final it runs a fourth check only. Every BC model keeps the weights
with the lowest held-out demo loss, while iql keeps its final weights. So
bc_final and bc_offline_success_final are bc and bc_offline_success trained
again with the same data, learning rate, steps, release weight, multi-scale
inputs and training seeds, keeping the weights after the last step instead.
They are evaluated with the existing bc, bc_offline_success and iql
checkpoints on the validation seeds in all three conditions. It writes
checkpoints/bc_final_seed{k}.pt, checkpoints/bc_offline_success_final_seed{k}.pt,
their histories, results/bc_final_weights.md and
results/bc_final_weights_episodes.json. It never overwrites a checkpoint: one
that already exists is kept and not trained again.

With --matched it runs the third analysis only. With --replay it trains
nothing and reruns every episode recorded in results/supplementary_episodes.json
with the same policy checkpoint, episode seed and condition, to log three
fields the first run did not keep: whether the panel touched the wall at
release, its speed then, and how much the actions changed from step to step.
Rollouts are deterministic, so each replay is the same episode again, and its
success, steps, final position error and failure type must equal the record
exactly. If any one does not, the script stops and writes nothing. Otherwise
it adds the three fields to each record and rewrites the episode file and
results/supplementary.md from it. Nothing is selected or tuned from the
replay: it repeats identical episodes to log more about them.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from drywall.bc import BCConfig, train_bc  # noqa: E402
from drywall.data import TransitionDataset  # noqa: E402
from drywall.evaluate import (  # noqa: E402
    STRICT_HEADER, STRICT_RULE, aggregate, evaluate, load_recorded, pooled, replay_recorded, save_recorded,
    strict_cells,
)
from drywall.experiment import (  # noqa: E402
    BC_LR, CONDITIONS, MULTISCALE, TEST2_SEEDS, TRAIN_SEEDS, VAL_SEEDS, iql_run_config, nominal, release_weight,
    script_args,
)
from drywall.iql import train_iql  # noqa: E402
from drywall.nets import MLPPolicy  # noqa: E402
from drywall.rollout import FAILURE_TYPES  # noqa: E402
from drywall.scripted import ScriptedConfig, ScriptedPolicy  # noqa: E402

CONTROL_POLICIES = ["bc", "bc_offline_success", "iql", "bc_iql"]
FACTOR_POLICIES = ["bc", "iql", "bc_iql"]
MATCHED_POLICIES = ["bc_matched", "iql", "bc_offline"]
FINAL_POLICIES = ["bc_final", "bc", "bc_offline_success_final", "bc_offline_success", "iql"]
SHIFT_FACTORS = {
    "heavy panel": dict(panel_mass_range=(3.0, 3.5)),
    "noisy estimates": dict(obs_noise_pos=0.004, obs_noise_rot=0.01),
    "wide poses": dict(panel_xy_range=0.09, panel_yaw_range=0.5, target_yz_range=(0.12, 0.09)),
}


def table(results: dict, first_line: str) -> str:
    """Pooled success, clean and strict success, force violations and failure types per policy and condition."""
    lines = [first_line, "",
             "| policy | condition | success | rate (95% Wilson) | per seed | clean success | clean rate (95% Wilson) | "
             + STRICT_HEADER + "force viol. | collision | " + " | ".join(FAILURE_TYPES) + " |",
             "| --- | --- | --- | --- | --- | --- | --- | " + STRICT_RULE + "--- | --- | "
             + " | ".join("---" for _ in FAILURE_TYPES) + " |"]
    for (policy, condition), parts in pooled(results).items():
        a = aggregate([s for _, summaries in parts for s in summaries])
        per_seed = " / ".join(f"{aggregate(s)['success_rate']:.2f}" for _, s in parts) if len(parts) > 1 else "-"
        lines.append(
            f"| {policy} | {condition} | {a['successes']}/{a['episodes']} | {a['success_rate']:.2f} "
            f"({a['ci_low']:.2f} to {a['ci_high']:.2f}) | {per_seed} | {a['clean_successes']}/{a['episodes']} | "
            f"{a['clean_success_rate']:.2f} ({a['clean_ci_low']:.2f} to {a['clean_ci_high']:.2f}) | "
            f"{strict_cells(a)}{a['force_violation_rate']:.2f} | {a['collision_rate']:.2f} | "
            + " | ".join(str(a["failures"][t]) for t in FAILURE_TYPES) + " |")
    return "\n".join(lines) + "\n"


def train_success_only(paths, scale) -> None:
    offline = TransitionDataset.load(paths.data / "offline.npz")
    keep = offline.episode_success[offline.episode_id]
    print(f"successful offline episodes: {int(offline.episode_success.sum())} of {offline.num_episodes}, "
          f"{int(keep.sum())} of {len(offline)} transitions")
    weight = release_weight(paths)
    for k in TRAIN_SEEDS:
        cfg = BCConfig(steps=scale.bc_steps, seed=k, lr=BC_LR, release_weight=weight, multiscale=MULTISCALE)
        policy, history = train_bc(offline.obs[keep], offline.actions[keep], offline.episode_id[keep], cfg)
        policy.save(paths.checkpoints / f"bc_offline_success_seed{k}.pt")
        (paths.results / f"bc_offline_success_history_seed{k}.json").write_text(json.dumps(history) + "\n")
        print(f"bc_offline_success seed {k}: best val loss {history['best_val_loss']:.4f} at step {history['best_step']}")


def train_matched(paths, scale) -> None:
    """IQL's own training code at beta = 0 on the offline data: behaviour cloning under exactly IQL's recipe."""
    offline = TransitionDataset.load(paths.data / "offline.npz")
    weight = release_weight(paths)
    for k in TRAIN_SEEDS:
        cfg = iql_run_config(scale.iql_steps, weight, seed=k, beta=0.0)
        policy, history = train_iql(offline, cfg, log_every=max(1, cfg.steps // 100))
        policy.save(paths.checkpoints / f"bc_matched_seed{k}.pt")
        clean = {key: v for key, v in history.items() if key != "critics"}
        (paths.results / f"bc_matched_history_seed{k}.json").write_text(json.dumps(clean) + "\n")
        print(f"bc_matched seed {k}: {cfg}; wrote", paths.show(paths.checkpoints / f"bc_matched_seed{k}.pt"))


def matched(paths, scale) -> None:
    seeds = list(VAL_SEEDS)[:scale.val_episodes]
    results, start = {}, time.time()
    for condition, make_cfg in CONDITIONS.items():
        cfg = make_cfg()
        for name in MATCHED_POLICIES:
            for k in TRAIN_SEEDS:
                policy = MLPPolicy.load(paths.checkpoints / f"{name}_seed{k}.pt")
                results[(name, k, condition)] = evaluate(policy, cfg, seeds, split="val")
                a = aggregate(results[(name, k, condition)])
                print(f"val {condition:10s} {name:10s} seed {k}: {a['successes']}/{a['episodes']} "
                      f"({time.time() - start:.0f} s)")
    first = (f"Validation seeds {seeds[0]} to {seeds[-1]}, not test seeds. bc_matched is IQL's training code with "
             "beta = 0 on the same offline data, steps, optimiser, network and final-step weights as iql, so the "
             "advantage weighting is the only difference between them. The iql settings were themselves chosen on "
             "the randomized validation seeds with training seed 0, so the iql row is optimistic for iql there.")
    (paths.results / "matched_control.md").write_text(table(results, first))
    save_recorded(results, paths.results / "matched_control_episodes.json")
    print("wrote", paths.show(paths.results / "matched_control.md"), "and",
          paths.show(paths.results / "matched_control_episodes.json"))


def final_sources(paths) -> dict:
    """Training data of the reported bc and bc_offline_success, loaded as 02_train_bc.py and train_success_only do."""
    with np.load(paths.data / "demos_converted.npz", allow_pickle=False) as z:
        demos = z["obs"], z["actions"], z["episode_id"]
    offline = TransitionDataset.load(paths.data / "offline.npz")
    keep = offline.episode_success[offline.episode_id]
    return {"bc": demos, "bc_offline_success": (offline.obs[keep], offline.actions[keep], offline.episode_id[keep])}


def train_final(paths, scale) -> None:
    """The reported BC recipe again with select_best=False, so the weights after the last step are kept, as iql does."""
    weight = release_weight(paths)
    for name, (obs, actions, episode_id) in final_sources(paths).items():
        for k in TRAIN_SEEDS:
            ckpt = paths.checkpoints / f"{name}_final_seed{k}.pt"
            if ckpt.exists():
                print("kept", paths.show(ckpt), "as it was, an existing checkpoint is never overwritten")
                continue
            cfg = BCConfig(steps=scale.bc_steps, seed=k, lr=BC_LR, release_weight=weight, multiscale=MULTISCALE,
                           select_best=False)
            start = time.time()
            policy, history = train_bc(obs, actions, episode_id, cfg)
            policy.save(ckpt)
            (paths.results / f"{name}_final_history_seed{k}.json").write_text(json.dumps(history) + "\n")
            print(f"{name}_final seed {k}: {cfg}, best val loss {history['best_val_loss']:.4f} at step "
                  f"{history['best_step']}, final {history['val_loss'][-1]:.4f} ({time.time() - start:.0f} s), wrote",
                  paths.show(ckpt))


def loss_parts(paths, scale) -> str:
    """Per training seed: the best step and both parts of the validation loss there and at the last step."""
    weight = release_weight(paths)
    rows, sizes, checks = [], {}, 0
    for name in final_sources(paths):
        for k in TRAIN_SEEDS:
            h = json.loads((paths.results / f"{name}_final_history_seed{k}.json").read_text())
            reported = paths.results / f"{name}_history_seed{k}.json"
            # Same validation loss at every check means the same training run, so its best step is the reported checkpoint.
            retraced = reported.exists() and json.loads(reported.read_text())["val_loss"] == h["val_loss"]
            best = h["step"].index(h["best_step"])
            sizes[name], checks = len(h["val_episodes"]), len(h["step"])
            rows.append(f"| {name} | {k} | {h['best_step']} | {h['val_motion_se'][best]:.4f} | "
                        f"{h['val_suction_ce'][best]:.4f} | {h['val_motion_se'][-1]:.4f} | {h['val_suction_ce'][-1]:.4f} | "
                        f"{'yes' if retraced else 'no'} |")
    head = ["## Validation loss at the best step and at the last step", "",
            "Validation here is the held-out tenth of each training set, split by whole episode: "
            f"{sizes['bc']} demonstrations for bc and {sizes['bc_offline_success']} successful offline episodes for "
            "bc_offline_success. Motion is the mean squared error of the six motion numbers. Suction is the mean "
            f"suction cross-entropy with each release step weighted by {weight:g}. The validation loss that picks the "
            "best step is their sum, and the best step is where the reported checkpoint stopped. Retraced says whether "
            f"the final-weight run had the reported run's validation loss at all {checks} checks, which makes it the "
            "same training run with a different step kept.", "",
            f"| model | training seed | best step | motion at best | suction at best | motion at step {scale.bc_steps} | "
            f"suction at step {scale.bc_steps} | retraced |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    return "\n".join(head + rows) + "\n"


def bc_final(paths, scale) -> None:
    seeds = list(VAL_SEEDS)[:scale.val_episodes]
    results, start = {}, time.time()
    for condition, make_cfg in CONDITIONS.items():
        cfg = make_cfg()
        for name in FINAL_POLICIES:
            for k in TRAIN_SEEDS:
                policy = MLPPolicy.load(paths.checkpoints / f"{name}_seed{k}.pt")
                results[(name, k, condition)] = evaluate(policy, cfg, seeds, split="val")
                a = aggregate(results[(name, k, condition)])
                print(f"val {condition:10s} {name:24s} seed {k}: {a['successes']}/{a['episodes']} "
                      f"({time.time() - start:.0f} s)")
    first = (f"Validation seeds {seeds[0]} to {seeds[-1]}, not test seeds, and nothing here touches either test block. "
             "The iql settings were chosen on the randomized validation seeds and the BC variant (release weight and "
             "multi-scale inputs) on the nominal validation seeds, both with training seed 0, so the iql rows are "
             "optimistic for iql in randomized and the BC rows are optimistic for BC in nominal. The bc_final and "
             "bc_offline_success_final rows are the reported BC recipe trained again with the weights after the last "
             f"of its {scale.bc_steps} steps, as iql keeps. The bc and bc_offline_success rows are the reported "
             "checkpoints, which keep the weights with the lowest held-out demo loss.")
    (paths.results / "bc_final_weights.md").write_text(table(results, first) + "\n" + loss_parts(paths, scale))
    save_recorded(results, paths.results / "bc_final_weights_episodes.json")
    print("wrote", paths.show(paths.results / "bc_final_weights.md"), "and",
          paths.show(paths.results / "bc_final_weights_episodes.json"))


def control(paths, scale) -> None:
    seeds = list(TEST2_SEEDS)[:scale.eval_episodes]
    results, start = {}, time.time()
    for condition, make_cfg in CONDITIONS.items():
        cfg = make_cfg()
        for name in CONTROL_POLICIES:
            for k in TRAIN_SEEDS:
                policy = MLPPolicy.load(paths.checkpoints / f"{name}_seed{k}.pt")
                results[(name, k, condition)] = evaluate(policy, cfg, seeds, split="test2")
                a = aggregate(results[(name, k, condition)])
                print(f"test2 {condition:10s} {name:18s} seed {k}: {a['successes']}/{a['episodes']} "
                      f"({time.time() - start:.0f} s)")
    write_control(results, seeds, paths)


def control_first_line(seeds) -> str:
    return (f"Second held-out block, seeds {seeds[0]} to {seeds[-1]}, run once after the main results to add one "
            "control (BC on the successful offline episodes only). No selection was made on these seeds.")


def write_control(results: dict, seeds, paths) -> None:
    (paths.results / "supplementary.md").write_text(table(results, control_first_line(seeds)))
    save_recorded(results, paths.results / "supplementary_episodes.json")
    print("wrote", paths.show(paths.results / "supplementary.md"), "and",
          paths.show(paths.results / "supplementary_episodes.json"))


def replay_control(paths) -> None:
    """Rerun the recorded second-block episodes, check each against its record, and add the release fields."""
    recorded = load_recorded(paths.results / "supplementary_episodes.json")
    n = sum(len(v) for v in recorded.values())
    start = time.time()
    def load(name, k, condition):
        return MLPPolicy.load(paths.checkpoints / f"{name}_seed{k}.pt")

    results = replay_recorded(recorded, load, split="test2")
    print(f"replayed {n} recorded episodes in {time.time() - start:.0f} s: every one matched its record "
          "in success, steps, final position error and failure type")
    seeds = [s["seed"] for s in next(iter(results.values()))]
    write_control(results, seeds, paths)


def factors(paths, scale) -> None:
    seeds = list(VAL_SEEDS)[:scale.val_episodes]
    results, start = {}, time.time()
    for factor, overrides in SHIFT_FACTORS.items():
        cfg = nominal(**overrides)
        results[("scripted", None, factor)] = evaluate(ScriptedPolicy(ScriptedConfig(), cfg), cfg, seeds, split="val")
        for name in FACTOR_POLICIES:
            for k in TRAIN_SEEDS:
                policy = MLPPolicy.load(paths.checkpoints / f"{name}_seed{k}.pt")
                results[(name, k, factor)] = evaluate(policy, cfg, seeds, split="val")
        print(f"{factor} done ({time.time() - start:.0f} s)")
    first = (f"Validation seeds {seeds[0]} to {seeds[-1]}, one shift factor at a time on top of nominal: heavy panel "
             "(3.0 to 3.5 kg), noisy estimates (4 mm, 0.01 rad), wide poses (panel xy 0.09 m, yaw 0.5 rad, target "
             "0.12 by 0.09 m). Diagnosis only, nothing was chosen from it.")
    (paths.results / "shift_factors.md").write_text(table(results, first))
    save_recorded(results, paths.results / "shift_factors_episodes.json")
    print("wrote", paths.show(paths.results / "shift_factors.md"), "and",
          paths.show(paths.results / "shift_factors_episodes.json"))


def options(parser) -> None:
    parser.add_argument("--replay", action="store_true",
                        help="rerun the recorded second-block episodes and add the release fields, training nothing")
    parser.add_argument("--matched", action="store_true", help="train and evaluate the bc_matched control only")
    parser.add_argument("--bc-final", action="store_true",
                        help="train BC keeping its final weights and compare it with the reported BC on validation seeds")


def main(argv=None) -> None:
    args, scale, paths = script_args(__doc__, argv, extra=options)
    if args.replay:
        replay_control(paths)
        return
    if args.matched:
        train_matched(paths, scale)
        matched(paths, scale)
        return
    if args.bc_final:
        train_final(paths, scale)
        bc_final(paths, scale)
        return
    train_success_only(paths, scale)
    control(paths, scale)
    factors(paths, scale)
    train_matched(paths, scale)
    matched(paths, scale)


if __name__ == "__main__":
    main()
