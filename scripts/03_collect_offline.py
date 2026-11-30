"""Collect the fixed offline dataset on the randomized condition from four sources of mixed quality.

The sources are the scripted controller with mild and with heavy action noise,
the scripted controller with occasional early releases and release tolerances
at the edge of the task's, and the seed-0 behaviour cloning policy with
exploration noise. Each source gets its own block of offline seeds.

Writes data/offline.npz and results/offline_composition.md.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drywall.experiment import OFFLINE_SEEDS, randomized, script_args  # noqa: E402
from drywall.nets import MLPPolicy  # noqa: E402
from drywall.rollout import collect  # noqa: E402
from drywall.scripted import ScriptedConfig, ScriptedPolicy  # noqa: E402

# (name, scripted config or None for the BC policy, exploration noise). Episode counts come from the Scale.
SOURCES = [
    ("scripted_noise_0.05", ScriptedConfig(action_noise=0.05), 0.0),
    ("scripted_noise_0.12", ScriptedConfig(action_noise=0.12), 0.0),
    ("scripted_early_release", ScriptedConfig(early_release_prob=0.02, release_pos_tol=0.020,
                                              release_rot_tol=math.radians(5.0)), 0.0),
    ("bc_seed0_explore_0.1", None, 0.1),
]


def main(argv=None) -> None:
    args, scale, paths = script_args(__doc__, argv)
    env_cfg = randomized()
    bc_path = paths.checkpoints / "bc_seed0.pt"
    datasets, rows, start = [], [], 0
    for (name, scripted_cfg, noise), n in zip(SOURCES, scale.offline_episodes):
        seeds = OFFLINE_SEEDS[start:start + n]
        start += n
        if scripted_cfg is None:
            make = lambda: MLPPolicy.load(bc_path)  # noqa: E731
        else:
            make = lambda c=scripted_cfg: ScriptedPolicy(c, env_cfg)  # noqa: E731
        ds, _ = collect(env_cfg, make, seeds, explore_noise=noise, source=name)
        datasets.append(ds)
        rows.append((name, ds.summary()))
        print(f"{name}: {ds.num_episodes} episodes, success {ds.summary()['success_rate']:.2f}")

    offline = datasets[0]
    for ds in datasets[1:]:
        offline = offline.concat(ds)
    offline.meta = {"condition": "randomized", "sources": [ds.meta for ds in datasets],
                    "episode_source": [ds.meta["source"] for ds in datasets for _ in range(ds.num_episodes)]}
    offline.validate()
    offline.save(paths.data / "offline.npz")

    total = offline.summary()
    lines = ["| source | episodes | transitions | success rate | mean return |", "| --- | --- | --- | --- | --- |"]
    for name, s in rows + [("all", total)]:
        lines.append(f"| {name} | {s['episodes']} | {s['transitions']} | {s['success_rate']:.2f} | {s['mean_return']:.2f} |")
    (paths.results / "offline_composition.md").write_text("\n".join(lines) + "\n")
    print("wrote", paths.show(paths.data / "offline.npz"))
    print("wrote", paths.show(paths.results / "offline_composition.md"))


if __name__ == "__main__":
    main()
