"""Behaviour cloning on the converted demonstrations, once per training seed.

It also trains on the first 10 and the first 20 demos only (by demo order), to
see how far a small number of demonstrations goes.

With --select it instead compares the learning rates in BC_LR_CANDIDATES on
the full demo set, training seed 0, by held-out demo validation loss only, and
writes results/bc_selection.md.

Writes checkpoints/bc_seed{k}.pt, checkpoints/bc_n{n}_seed{k}.pt and their
histories in results/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from drywall.bc import BCConfig, train_bc  # noqa: E402
from drywall.rollout import FAILURE_TYPES  # noqa: E402
from drywall.evaluate import aggregate, evaluate  # noqa: E402
from drywall.experiment import (  # noqa: E402
    BC_LR, BC_LR_CANDIDATES, MULTISCALE, RELEASE_WEIGHT_CAP, TRAIN_SEEDS, VAL_SEEDS, first_episodes, nominal,
    release_weight, script_args,
)


def options(parser) -> None:
    parser.add_argument("--lr", type=float, default=BC_LR)
    parser.add_argument("--select", action="store_true", help="compare learning rates on validation loss")
    parser.add_argument("--ladder", action="store_true", help="score the declared policy variants on validation seeds")


LADDER = [("A", "plain BC", False, False), ("B", "A plus the release weight", True, False),
          ("C", "B plus multi-scale inputs", True, True)]


def ladder(obs, actions, episode_id, steps: int, n_val: int, paths) -> None:
    """Train each declared variant on all demos, seed 0, and score it on nominal validation seeds."""
    weight = release_weight(paths, use=True)
    seeds = list(VAL_SEEDS)[:n_val]
    lines = ["## Release weight", "",
             f"Held steps divided by release steps in the converted demonstrations, capped at {RELEASE_WEIGHT_CAP:g}: "
             f"{weight:.2f}. The same number is used for every BC and IQL model that uses the weight.", "",
             "## Variant ladder", "",
             f"Training seed 0, all demos, lr {BC_LR}, {steps} steps, scored on {len(seeds)} validation seeds of the "
             "nominal condition. Ties go to the simpler row.", "",
             "| row | variant | success | rate (95% Wilson) | " + " | ".join(FAILURE_TYPES) + " |",
             "| --- | --- | --- | --- | " + " | ".join("---" for _ in FAILURE_TYPES) + " |"]
    for row, text, use_weight, multiscale in LADDER:
        cfg = BCConfig(steps=steps, seed=0, lr=BC_LR, release_weight=weight if use_weight else 1.0, multiscale=multiscale)
        policy, _ = train_bc(obs, actions, episode_id, cfg)
        a = aggregate(evaluate(policy, nominal(), seeds, split="val"))
        lines.append(f"| {row} | {text} | {a['successes']}/{a['episodes']} | {a['success_rate']:.2f} "
                     f"({a['ci_low']:.2f} to {a['ci_high']:.2f}) | " + " | ".join(str(a["failures"][t]) for t in FAILURE_TYPES) + " |")
        print(lines[-1])
    path = paths.results / "bc_selection.md"
    head = path.read_text().split("## Release weight")[0] if path.exists() else ""
    path.write_text(head.rstrip() + "\n\n" + "\n".join(lines) + "\n")
    print("wrote", paths.show(path))


def select(obs, actions, episode_id, steps: int, paths) -> None:
    lines = [f"Behaviour cloning learning rate, all {len(np.unique(episode_id))} demos, training seed 0, {steps} steps, "
             "judged on the loss of the held-out demos only.", "",
             "| lr | best val loss | at step | final val loss | final train loss | chosen |", "| --- | --- | --- | --- | --- | --- |"]
    runs = []
    for lr in BC_LR_CANDIDATES:
        _, h = train_bc(obs, actions, episode_id, BCConfig(steps=steps, seed=0, lr=lr))
        runs.append((lr, h))
        print(f"lr {lr}: best val loss {h['best_val_loss']:.4f} at step {h['best_step']}")
    best = min(runs, key=lambda r: r[1]["best_val_loss"])[0]
    for lr, h in runs:
        lines.append(f"| {lr} | {h['best_val_loss']:.4f} | {h['best_step']} | {h['val_loss'][-1]:.4f} | "
                     f"{h['train_loss'][-1]:.4f} | {'yes' if lr == best else ''} |")
    (paths.results / "bc_selection.md").write_text("\n".join(lines) + "\n")
    print(f"chosen lr {best}")
    print("wrote", paths.show(paths.results / "bc_selection.md"))


def main(argv=None) -> None:
    args, scale, paths = script_args(__doc__, argv, extra=options)
    with np.load(paths.data / "demos_converted.npz", allow_pickle=False) as z:
        obs, actions, episode_id = z["obs"], z["actions"], z["episode_id"]
    print(f"{len(obs)} steps from {len(np.unique(episode_id))} converted demos")
    if args.select:
        select(obs, actions, episode_id, scale.bc_steps, paths)
        return
    if args.ladder:
        ladder(obs, actions, episode_id, scale.bc_steps, scale.val_episodes, paths)
        return
    weight = release_weight(paths)
    print(f"release weight {weight:.2f}, multi-scale inputs {MULTISCALE}")
    subsets = [("bc", np.ones(len(obs), dtype=bool))]
    subsets += [(f"bc_n{n}", first_episodes(episode_id, n)) for n in scale.demo_counts]
    for k in TRAIN_SEEDS:
        cfg = BCConfig(steps=scale.bc_steps, seed=k, lr=args.lr, release_weight=weight, multiscale=MULTISCALE)
        for name, keep in subsets:
            policy, history = train_bc(obs[keep], actions[keep], episode_id[keep], cfg)
            policy.save(paths.checkpoints / f"{name}_seed{k}.pt")
            (paths.results / f"{name}_history_seed{k}.json").write_text(json.dumps(history) + "\n")
            print(f"{name} seed {k}: {len(np.unique(episode_id[keep]))} demos, {int(keep.sum())} steps, "
                  f"best val loss {history['best_val_loss']:.4f} at step {history['best_step']}")
            print("wrote", paths.show(paths.checkpoints / f"{name}_seed{k}.pt"), "and",
                  paths.show(paths.results / f"{name}_history_seed{k}.json"))


if __name__ == "__main__":
    main()
