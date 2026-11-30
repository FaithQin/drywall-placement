"""The one final evaluation on the held-out test seeds.

Every policy, every training seed and every condition is run on the same test
seeds. The scripted controller without noise is the reference row. It's the
only script allowed to use TEST_SEEDS, and a test checks that.

Writes results/eval.csv, results/table.md, results/failures.md,
results/summary.json (pooled numbers for the report) and
results/eval_episodes.json (every episode summary, which the figures script
reads to pick the episodes it replays as GIFs).

With --from-recorded it runs no episode at all: it reads
results/eval_episodes.json and rebuilds every table from those summaries, so a
new statistic can be added without touching the test seeds again.

With --replay it reruns every episode recorded in results/eval_episodes.json
with the same policy checkpoint, episode seed and condition, to log three
fields the first run did not keep: whether the panel touched the wall at
release, its speed then, and how much the actions changed from step to step.
Rollouts are deterministic, so each replay is the same episode again, and its
success, steps, final position error and failure type must equal the record
exactly. If any one does not, the script stops and writes nothing. Otherwise
it adds the three fields to each record and rewrites the episode file and
every table from it. Nothing is selected or tuned from the replay: it repeats
identical episodes to log more about them.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drywall.evaluate import (  # noqa: E402
    aggregate, evaluate, load_recorded, replay_recorded, save_recorded, summary_table, write_csv, write_failures,
    write_table,
)
from drywall.experiment import CONDITIONS, TEST_SEEDS, TRAIN_SEEDS, script_args  # noqa: E402
from drywall.nets import MLPPolicy  # noqa: E402
from drywall.scripted import ScriptedConfig, ScriptedPolicy  # noqa: E402

LEARNED = ["bc", "iql", "bc_offline", "bc_iql"]  # plus bc_n{n} for each demo count in the scale


def options(parser) -> None:
    parser.add_argument("--from-recorded", action="store_true",
                        help="rebuild the tables from results/eval_episodes.json without running any episode")
    parser.add_argument("--replay", action="store_true",
                        help="rerun the recorded episodes, check each against its record, and add the release fields")


def load_policy(paths, name: str, k, condition: str):
    if name == "scripted":
        return ScriptedPolicy(ScriptedConfig(), CONDITIONS[condition]())
    return MLPPolicy.load(paths.checkpoints / f"{name}_seed{k}.pt")


def write_tables(results: dict, paths) -> None:
    write_csv(results, paths.results / "eval.csv")
    write_table(results, paths.results / "table.md")
    write_failures(results, paths.results / "failures.md")
    (paths.results / "summary.json").write_text(json.dumps(summary_table(results), indent=2) + "\n")
    for name in ("eval.csv", "table.md", "failures.md", "summary.json"):
        print("wrote", paths.show(paths.results / name))


def main(argv=None) -> None:
    args, scale, paths = script_args(__doc__, argv, extra=options)
    if args.from_recorded:
        results = load_recorded(paths.results / "eval_episodes.json")
        print(f"rebuilding from {sum(len(v) for v in results.values())} recorded episodes, no episode run")
        write_tables(results, paths)
        return
    if args.replay:
        recorded = load_recorded(paths.results / "eval_episodes.json")
        n = sum(len(v) for v in recorded.values())
        start = time.time()
        results = replay_recorded(recorded, lambda name, k, c: load_policy(paths, name, k, c), split="test")
        print(f"replayed {n} recorded episodes in {time.time() - start:.0f} s: every one matched its record "
              "in success, steps, final position error and failure type")
        save_recorded(results, paths.results / "eval_episodes.json")
        print("wrote", paths.show(paths.results / "eval_episodes.json"))
        write_tables(results, paths)
        return
    seeds = list(TEST_SEEDS)[:scale.eval_episodes]
    learned = [f"bc_n{n}" for n in scale.demo_counts] + LEARNED
    results = {}
    start = time.time()
    for condition, make_cfg in CONDITIONS.items():
        cfg = make_cfg()
        jobs = [("scripted", None, ScriptedPolicy(ScriptedConfig(), cfg))]
        jobs += [(name, k, MLPPolicy.load(paths.checkpoints / f"{name}_seed{k}.pt")) for name in learned for k in TRAIN_SEEDS]
        for name, k, policy in jobs:
            results[(name, k, condition)] = evaluate(policy, cfg, seeds, split="test")
            a = aggregate(results[(name, k, condition)])
            print(f"{condition:10s} {name:10s} seed {'-' if k is None else k}: "
                  f"{a['successes']}/{a['episodes']} ({time.time() - start:.0f} s)")

    save_recorded(results, paths.results / "eval_episodes.json")
    print("wrote", paths.show(paths.results / "eval_episodes.json"))
    write_tables(results, paths)


if __name__ == "__main__":
    main()
