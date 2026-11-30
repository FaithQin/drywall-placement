"""Offline training on the fixed dataset: IQL, plain BC on the same data, and IQL started from BC.

For every training seed this trains three policies.

* iql: IQL from scratch on data/offline.npz.
* bc_offline: plain behaviour cloning on every offline transition. It sees the
  same data as IQL without the reward, so it separates "more data" from "RL".
* bc_iql: IQL on the offline data plus the relabelled demonstrations, with the
  policy started from that seed's BC checkpoint.

With --diagnose it trains IQL at a few reward scales and records how the
policy weights behave, without running any episode. With --select it trains a
small grid of IQL settings on training seed 0, scores each on the validation
seeds of the randomized condition, and writes results/iql_selection.md. Nothing
here ever runs a test seed.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drywall.bc import BCConfig, train_bc  # noqa: E402
from drywall.data import TransitionDataset  # noqa: E402
from drywall.evaluate import advantage_weight_stats, aggregate, evaluate, pick_best  # noqa: E402
from drywall.experiment import (  # noqa: E402
    BC_LR, IQL_SETTINGS, MULTISCALE, TRAIN_SEEDS, VAL_SEEDS, iql_run_config, randomized, release_weight, script_args,
)
from drywall.iql import IQLConfig, train_iql  # noqa: E402
from drywall.nets import MLPPolicy  # noqa: E402

# IQL_SETTINGS lives in drywall/experiment.py, so 07_supplementary.py trains its matched control with the
# same recipe. The defaults below reproduce the reported run.
SELECTION_GRID = [dict(expectile=e, beta=b) for e in (0.7, 0.9) for b in (1.0, 3.0, 10.0)]


def log_every(cfg: IQLConfig) -> int:
    """About 100 logged points per run, whatever its length."""
    return max(1, cfg.steps // 100)


def save_history(history: dict, path: Path) -> None:
    clean = {k: v for k, v in history.items() if k != "critics"}  # the trained critics are not JSON
    path.write_text(json.dumps(clean) + "\n")


def options(parser) -> None:
    parser.add_argument("--expectile", type=float, default=IQL_SETTINGS["expectile"])
    parser.add_argument("--beta", type=float, default=IQL_SETTINGS["beta"])
    parser.add_argument("--reward-scale", type=float, default=IQL_SETTINGS["reward_scale"])
    parser.add_argument("--steps", type=int, default=None, help="IQL gradient steps (default from the scale)")
    parser.add_argument("--select", action="store_true", help="score a small grid on the validation seeds")
    parser.add_argument("--diagnose", default=None, help="comma separated reward scales to compare, no episodes run")


def diagnose(base: IQLConfig, offline: TransitionDataset, scales, paths) -> None:
    """Train IQL at several reward scales and record how its policy weights behave. No episodes are run."""
    lines = [f"## Reward scale diagnostic", "",
             f"IQL on the offline data only, training seed 0, {base.steps} steps, expectile {base.expectile}, "
             f"beta {base.beta}, weight cap {base.adv_clip}. The first two columns average the last three logged "
             "batches. The last four are computed once at the end of training over every offline transition.", "",
             "| reward scale | mean adv (last logs) | mean weight (last logs) | mean adv | mean weight | "
             "weights at cap | weights within 0.5 of 1 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for scale in scales:
        cfg = replace(base, seed=0, reward_scale=scale)
        _, history = train_iql(offline, cfg, log_every=log_every(cfg))
        stats = advantage_weight_stats(history["critics"], offline.obs, offline.actions, cfg.beta, cfg.adv_clip)
        last_adv = sum(history["mean_adv"][-3:]) / len(history["mean_adv"][-3:])
        last_w = sum(history["mean_weight"][-3:]) / len(history["mean_weight"][-3:])
        lines.append(f"| {scale} | {last_adv:.3f} | {last_w:.2f} | {stats['mean_adv']:.3f} | {stats['mean_weight']:.2f} | "
                     f"{stats['frac_clipped']:.3f} | {stats['frac_near_one']:.3f} |")
        print(lines[-1])
    (paths.results / "iql_reward_scale.md").write_text("\n".join(lines) + "\n")
    print("wrote", paths.show(paths.results / "iql_reward_scale.md"))


def select(base: IQLConfig, offline: TransitionDataset, n_val: int, paths) -> None:
    """Score every grid point on validation seeds and mark the one ``pick_best`` chooses."""
    seeds = list(VAL_SEEDS)[:n_val]
    rows = []
    for point in SELECTION_GRID:
        cfg = replace(base, seed=0, **point)
        policy, _ = train_iql(offline, cfg, log_every=log_every(cfg))
        summaries = evaluate(policy, randomized(), seeds, split="val")
        a = aggregate(summaries)
        rows.append({**point, "successes": a["successes"], "episodes": a["episodes"], "success_rate": a["success_rate"],
                     "ci_low": a["ci_low"], "ci_high": a["ci_high"], "force_violation_rate": a["force_violation_rate"],
                     "collision_rate": a["collision_rate"], "failures": a["failures"],
                     "mean_return": sum(s["return"] for s in summaries) / len(summaries)})
        print(f"expectile {cfg.expectile} beta {cfg.beta}: {a['successes']}/{a['episodes']}")
    best = pick_best(rows)
    diagnostic = paths.results / "iql_reward_scale.md"
    lines = [diagnostic.read_text() if diagnostic.exists() else "", "## Selection on validation seeds", "",
             f"IQL settings scored on {len(seeds)} validation seeds of the randomized condition, training seed 0, "
             f"{base.steps} steps, reward scale {base.reward_scale}. Chosen by most successes, then fewer force "
             "violations, then the smaller beta.", "",
             "| expectile | beta | success | rate (95% Wilson) | force viol. | collision | mean return | chosen |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['expectile']} | {r['beta']} | {r['successes']}/{r['episodes']} | {r['success_rate']:.2f} "
                     f"({r['ci_low']:.2f} to {r['ci_high']:.2f}) | {r['force_violation_rate']:.2f} | "
                     f"{r['collision_rate']:.2f} | {r['mean_return']:.2f} | {'yes' if r is best else ''} |")
    (paths.results / "iql_selection.md").write_text("\n".join(lines) + "\n")
    (paths.results / "iql_selection.json").write_text(json.dumps({"reward_scale": base.reward_scale, "rows": rows}) + "\n")
    print(f"chosen: --expectile {best['expectile']} --beta {best['beta']} --reward-scale {base.reward_scale}")
    print("wrote", paths.show(paths.results / "iql_selection.md"), "and", paths.show(paths.results / "iql_selection.json"))


def main(argv=None) -> None:
    args, scale, paths = script_args(__doc__, argv, extra=options)
    base = iql_run_config(args.steps or scale.iql_steps, release_weight(paths), expectile=args.expectile,
                          beta=args.beta, reward_scale=args.reward_scale)
    offline = TransitionDataset.load(paths.data / "offline.npz")
    if args.diagnose:
        diagnose(base, offline, [float(x) for x in args.diagnose.split(",")], paths)
        return
    if args.select:
        select(base, offline, scale.val_episodes, paths)
        return

    demos = TransitionDataset.load(paths.data / "demos_relabelled.npz")
    combined = offline.concat(demos)
    print(f"offline {len(offline)} transitions, with demos {len(combined)}; IQL settings {base}")
    for k in TRAIN_SEEDS:
        cfg = replace(base, seed=k)
        runs = {
            "iql": lambda: train_iql(offline, cfg, log_every=log_every(cfg)),
            "bc_offline": lambda: train_bc(offline.obs, offline.actions, offline.episode_id,
                                           BCConfig(steps=scale.bc_steps, seed=k, lr=BC_LR,
                                                    release_weight=base.release_weight, multiscale=MULTISCALE)),
            "bc_iql": lambda: train_iql(combined, cfg, log_every=log_every(cfg),
                                         policy_init=MLPPolicy.load(paths.checkpoints / f"bc_seed{k}.pt")),
        }
        for name, train in runs.items():
            policy, history = train()
            policy.save(paths.checkpoints / f"{name}_seed{k}.pt")
            save_history(history, paths.results / f"{name}_history_seed{k}.json")
            print(f"seed {k} {name}: wrote", paths.show(paths.checkpoints / f"{name}_seed{k}.pt"), "and",
                  paths.show(paths.results / f"{name}_history_seed{k}.json"))


if __name__ == "__main__":
    main()
