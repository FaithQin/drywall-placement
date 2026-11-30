"""Figures and rollout GIFs from the saved results.

The success rate figure and the training curves are drawn from the files the
earlier scripts wrote. The GIFs replay single episodes that 05_evaluate.py
already ran, taking their seeds from results/eval_episodes.json, and each
replay is checked against the recorded outcome. Replaying a recorded episode
to film it measures nothing new, so no result here depends on a fresh test run.

Each bar pools the episodes of every training seed. A small marker on top of
the bar shows each training seed's own rate, so the spread between seeds is
visible next to the interval.

Writes results/success_rates.png, results/clean_success_rates.png,
results/strict_success_rates.png, results/training_curves.png,
media/bc_rollout.gif, media/iql_rollout.gif and media/learned_failure.gif.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from drywall.env import DrywallEnv  # noqa: E402
from drywall.evaluate import aggregate  # noqa: E402
from drywall.experiment import CONDITIONS, TRAIN_SEEDS, script_args  # noqa: E402
from drywall.nets import MLPPolicy  # noqa: E402
from drywall.rollout import run_policy_episode  # noqa: E402
from drywall.video import save_gif  # noqa: E402

GIF_SIZE = (270, 480)  # height, width: learned policies can run 150 steps, so smaller frames keep the files small
LABELS = {"scripted": "scripted reference", "bc": "BC (all demos)", "iql": "IQL (offline)",
          "bc_offline": "BC (offline data)", "bc_iql": "IQL from BC (offline + demos)"}
# Gray levels and hatches, so the bars stay apart in grayscale and in print.
FILLS = {"scripted": ("0.15", ""), "bc": ("0.45", ""), "iql": ("0.75", ""),
         "bc_offline": ("1.0", "///"), "bc_iql": ("1.0", "...")}
SMALL_DEMO_FILLS = [("1.0", "\\\\"), ("1.0", "xx")]


def label(policy: str) -> str:
    if policy.startswith("bc_n"):
        return f"BC (first {policy[4:]} demos)"
    return LABELS[policy]


def fill(policy: str, small_index: int):
    return FILLS.get(policy) or SMALL_DEMO_FILLS[small_index % len(SMALL_DEMO_FILLS)]


def pooled_by_policy(episodes: dict) -> dict:
    out = {}
    for key, summaries in episodes.items():
        policy, _, condition = key.split("|")
        out.setdefault((policy, condition), []).extend(summaries)
    return out


KINDS = {
    "success": (("success_rate", "ci_low", "ci_high"), "success rate"),
    "clean": (("clean_success_rate", "clean_ci_low", "clean_ci_high"), "clean success rate"),
    "strict": (("strict_success_rate", "strict_ci_low", "strict_ci_high"), "strict success rate"),
}
SEED_MARKER = dict(marker="o", markersize=3.5, markerfacecolor="white", markeredgecolor="black",
                   markeredgewidth=0.8, linestyle="none", zorder=4)


def per_seed_rates(episodes: dict, policy: str, condition: str, rate_key: str) -> list:
    """Each training seed's own rate. Empty for the scripted reference, which has no training seed."""
    out = []
    for key, summaries in episodes.items():
        name, seed, cond = key.split("|")
        if name == policy and cond == condition and seed != "":
            out.append(aggregate(summaries)[rate_key])
    return out


def success_figure(episodes: dict, path: Path, kind: str = "success") -> None:
    """Grouped bars with Wilson intervals over pooled seeds, and one marker per training seed.

    ``kind="clean"`` counts only successes with no force violation or collision, and ``kind="strict"`` only
    clean successes where the panel touched the wall and was nearly still when suction went off.
    """
    (rate_key, low_key, high_key), ylabel = KINDS[kind]
    pooled = pooled_by_policy(episodes)
    policies = list(dict.fromkeys(key.split("|")[0] for key in episodes))  # the order 05 evaluated them in
    small = [p for p in policies if p.startswith("bc_n")]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.8 / len(policies)
    for i, policy in enumerate(policies):
        xs, rates, lows, highs = [], [], [], []
        for j, condition in enumerate(CONDITIONS):
            a = aggregate(pooled[(policy, condition)])
            xs.append(j + (i - (len(policies) - 1) / 2) * width)
            rates.append(a[rate_key])
            # Clamped at zero: at 0 or n successes the bound can land a rounding error past the rate.
            lows.append(max(0.0, a[rate_key] - a[low_key]))
            highs.append(max(0.0, a[high_key] - a[rate_key]))
        color, hatch = fill(policy, small.index(policy) if policy in small else 0)
        ax.bar(xs, rates, width * 0.9, color=color, hatch=hatch, edgecolor="black", linewidth=0.6,
               label=label(policy))
        ax.errorbar(xs, rates, yerr=[lows, highs], fmt="none", ecolor="black", elinewidth=0.8, capsize=2)
        for x, condition in zip(xs, CONDITIONS):
            seed_rates = per_seed_rates(episodes, policy, condition, rate_key)
            ax.plot([x] * len(seed_rates), seed_rates, **SEED_MARKER)
    ax.plot([], [], label="one training seed", **SEED_MARKER)
    ax.set_xticks(range(len(CONDITIONS)), list(CONDITIONS))
    ax.set_xlabel("evaluation condition")
    ax.set_ylabel(f"{ylabel}\n(bars: seeds pooled, 95% Wilson;\nmarkers: each training seed)", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", color="0.9", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def curves_figure(results: Path, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    styles = ["-", "--", ":"]
    for k, style in zip(TRAIN_SEEDS, styles):
        bc = json.loads((results / f"bc_history_seed{k}.json").read_text())
        axes[0].plot(bc["step"], bc["val_loss"], style, color="black", label=f"seed {k}")
        for name, color in (("iql", "black"), ("bc_iql", "0.55")):
            h = json.loads((results / f"{name}_history_seed{k}.json").read_text())
            label = f"{name} seed {k}"
            axes[1].plot(h["step"], h["mean_v"], style, color=color, label=label)
            axes[2].plot(h["step"], h["mean_weight"], style, color=color, label=label)
    titles = [("BC on demos", "validation loss"), ("IQL value", "mean V(s) on batch"),
              ("IQL policy weights", "mean exp(beta * advantage)")]
    for ax, (title, ylabel) in zip(axes, titles):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("gradient step")
        ax.set_ylabel(ylabel)
        ax.grid(color="0.9", linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def replay(policy_name: str, train_seed: int, condition: str, record: dict, paths, out: Path) -> str:
    """Re-run one recorded episode with frames on, check it matches the record, and save it."""
    policy = MLPPolicy.load(paths.checkpoints / f"{policy_name}_seed{train_seed}.pt")
    env = DrywallEnv(CONDITIONS[condition](), render_size=GIF_SIZE)
    r = run_policy_episode(env, policy, record["seed"], record_frames=True)
    env.close()
    if r.summary["failure_type"] != record["failure_type"] or r.summary["steps"] != record["steps"]:
        raise RuntimeError(f"replay of {policy_name} seed {record['seed']} does not match the recorded episode")
    save_gif(r.frames, out)
    return r.summary["failure_type"]


def pick(summaries: list, want_success: bool):
    for s in summaries:
        if s["success"] == want_success:
            return s
    return None


def options(parser) -> None:
    parser.add_argument("--no-gifs", action="store_true", help="draw the figures only, replaying no episode")


def main(argv=None) -> None:
    args, scale, paths = script_args(__doc__, argv, extra=options)
    episodes = json.loads((paths.results / "eval_episodes.json").read_text())
    success_figure(episodes, paths.results / "success_rates.png")
    print("wrote", paths.show(paths.results / "success_rates.png"))
    success_figure(episodes, paths.results / "clean_success_rates.png", kind="clean")
    print("wrote", paths.show(paths.results / "clean_success_rates.png"),
          "(success with no force violation and no collision)")
    success_figure(episodes, paths.results / "strict_success_rates.png", kind="strict")
    print("wrote", paths.show(paths.results / "strict_success_rates.png"),
          "(clean success with wall contact and a slow panel at release)")
    curves_figure(paths.results, paths.results / "training_curves.png")
    print("wrote", paths.show(paths.results / "training_curves.png"))
    if args.no_gifs:
        return

    for name in ("bc", "iql"):
        summaries = episodes[f"{name}|0|nominal"]
        record = pick(summaries, True) or summaries[0]
        kind = replay(name, 0, "nominal", record, paths, paths.media / f"{name}_rollout.gif")
        print(f"wrote {paths.show(paths.media / f'{name}_rollout.gif')} (seed-0 {name}, nominal, episode seed {record['seed']}: {kind})")

    summaries = episodes["bc|0|shifted"]
    record = pick(summaries, False)
    if record is None:
        record = summaries[0]
        print("the seed-0 BC policy did not fail on any shifted test episode, so the GIF shows its first episode")
    kind = replay("bc", 0, "shifted", record, paths, paths.media / "learned_failure.gif")
    print(f"wrote {paths.show(paths.media / 'learned_failure.gif')} (seed-0 BC, shifted, episode seed {record['seed']}): "
          f"failure type {kind}")


if __name__ == "__main__":
    main()
