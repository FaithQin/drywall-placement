"""Collect scripted demonstrations, make them look like handheld recordings, and convert them back.

The scripted demonstrator runs on the nominal condition with a pose trace
recorded at 50 Hz until enough episodes succeed. Failed episodes are thrown
away and counted. Each trace becomes a raw handheld-style demo, the raw demos
are converted to robot observations and actions, and the converted episodes
are also given rewards recomputed from their observations, so that they can be
added to the offline RL dataset later.

Writes data/demos_raw.npz, data/demos_converted.npz, data/demos_relabelled.npz
and results/demo_conversion.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from drywall import demos  # noqa: E402
from drywall.data import TransitionDataset  # noqa: E402
from drywall.env import DrywallEnv  # noqa: E402
from drywall.experiment import DEMO_ACTION_NOISE, DEMO_SEEDS, nominal, script_args  # noqa: E402
from drywall.obs import encode_obs  # noqa: E402
from drywall.relabel import relabel_episode  # noqa: E402
from drywall.rollout import run_policy_episode  # noqa: E402
from drywall.scripted import ScriptedConfig, ScriptedPolicy  # noqa: E402

# The demonstrator moves at 80 percent of the robot's step limit (speed scales the cap on each step's
# translation and rotation), as a person demonstrating for a robot is asked to move at speeds it can match.
DEMO_POLICY = ScriptedConfig(action_noise=DEMO_ACTION_NOISE, speed=0.8)


def relabelled_episode(demo, T_base_target, env_cfg) -> dict:
    """One converted demo as transitions with recomputed rewards.

    The last step has no next observation in the converted arrays, so it is
    built from the final resampled poses. The episode ends there as a success.
    """
    ep = demos.convert_episode(demo, T_base_target)
    holding = bool(ep.actions[-1, 6] > 0)  # suction at the end of the last step, which is also the attached flag
    final_obs = encode_obs(ep.T_base_tool[-1], ep.T_base_panel[-1], T_base_target, holding, holding)
    next_obs = np.concatenate([ep.obs[1:], final_obs[None]])
    m = len(ep.obs)
    terminated = np.zeros(m, dtype=bool)
    terminated[-1] = True
    rewards = relabel_episode(ep.obs, ep.actions, next_obs, terminated, terminated & bool(demo.success), env_cfg)
    return {"obs": ep.obs, "actions": ep.actions, "rewards": rewards, "next_obs": next_obs,
            "terminated": terminated, "truncated": np.zeros(m, dtype=bool), "success": bool(demo.success),
            "kept": ep.kept}


def main(argv=None) -> None:
    args, scale, paths = script_args(__doc__, argv)
    env_cfg = nominal(trace_hz=50)
    env = DrywallEnv(env_cfg)
    policy = ScriptedPolicy(DEMO_POLICY, env_cfg)

    raw, targets, kept_seeds, failed_seeds = [], [], [], []
    for seed in DEMO_SEEDS:
        if len(raw) == scale.n_demos:
            break
        r = run_policy_episode(env, policy, seed)
        if not r.summary["success"]:
            failed_seeds.append(seed)
            continue
        raw.append(demos.synthesize_raw(r.trace, r.T_base_target, True, len(raw), np.random.default_rng([seed, 3])))
        targets.append(r.T_base_target)
        kept_seeds.append(seed)
    env.close()
    if len(raw) < scale.n_demos:
        raise RuntimeError(f"only {len(raw)} successful demos in {len(DEMO_SEEDS)} seeds")

    meta = {"seeds": kept_seeds, "failed_seeds": failed_seeds, "demonstrator": vars(DEMO_POLICY),
            "condition": "nominal"}
    demos.save_raw(raw, paths.data / "demos_raw.npz", meta=meta)
    raw, meta = demos.load_raw(paths.data / "demos_raw.npz")  # convert what was saved, as a real pipeline would

    conv = demos.convert(raw, np.stack(targets))
    np.savez(paths.data / "demos_converted.npz", obs=conv["obs"], actions=conv["actions"],
             episode_id=conv["episode_id"], step=conv["step"], episode_success=conv["episode_success"],
             kept=conv["kept"], demo_episode_id=conv["demo_episode_id"], meta=np.array(json.dumps(meta)))

    episodes = [relabelled_episode(d, T, env_cfg) for d, T in zip(raw, targets)]
    episodes = [e for e in episodes if e["kept"]]
    relabelled = TransitionDataset.from_episodes(
        episodes, meta={"source": "demos_relabelled", "seeds": [s for s, k in zip(kept_seeds, conv["kept"]) if k],
                        "note": "rewards recomputed from observations, force and collision terms taken as zero"})
    relabelled.validate()
    relabelled.save(paths.data / "demos_relabelled.npz")

    stats = {**conv["stats"], "attempts": len(kept_seeds) + len(failed_seeds), "demonstrator_failures": len(failed_seeds),
             "failed_seeds": failed_seeds, "relabelled": relabelled.summary()}
    (paths.results / "demo_conversion.json").write_text(json.dumps(stats, indent=2) + "\n")

    print(f"{len(kept_seeds)} demos kept from {stats['attempts']} attempts ({len(failed_seeds)} demonstrator failures)")
    print(f"conversion kept {conv['stats']['episodes_kept']} of {conv['stats']['episodes_in']}, "
          f"{conv['stats']['total_steps']} steps, clipped {conv['stats']['frac_clipped']:.3f}, "
          f"clamped {conv['stats']['frac_clamped']:.3f}")
    for name in ("demos_raw.npz", "demos_converted.npz", "demos_relabelled.npz"):
        print("wrote", paths.show(paths.data / name))
    print("wrote", paths.show(paths.results / "demo_conversion.json"))


if __name__ == "__main__":
    main()
