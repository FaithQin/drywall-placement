"""Record one scripted episode as a GIF.

Examples:
    python scripts/record_rollout.py --seed 0 --out media/scripted_rollout.gif
    python scripts/record_rollout.py --seed 1 --early-release-prob 0.1 --out media/scripted_failure.gif
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drywall import scene  # noqa: E402
from drywall.env import DrywallEnv, EnvConfig  # noqa: E402
from drywall.experiment import REPO_ROOT, Paths  # noqa: E402
from drywall.scripted import ScriptedConfig, ScriptedPolicy, run_episode  # noqa: E402
from drywall.video import save_gif  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="media/scripted_rollout.gif")
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--action-noise", type=float, default=0.0)
    parser.add_argument("--early-release-prob", type=float, default=0.0)
    parser.add_argument("--settle", type=float, default=1.0, help="seconds of physics shown after the episode ends")
    args = parser.parse_args()

    env_cfg = EnvConfig()
    policy = ScriptedPolicy(
        ScriptedConfig(action_noise=args.action_noise, early_release_prob=args.early_release_prob), env_cfg
    )
    env = DrywallEnv(env_cfg)
    frames: list = []
    result = run_episode(env, policy, args.seed, frames=frames)
    # Keep the physics running for a moment so a held panel or a falling one is visible.
    for _ in range(int(args.settle * scene.CONTROL_HZ)):
        for _ in range(scene.SUBSTEPS):
            env.physics_step()
        frames.append(env.render())
    path = save_gif(frames, args.out, args.fps)
    env.close()
    outcome = "success" if result["success"] else ("drop" if result["dropped"] else "timeout")
    print(
        f"seed {args.seed}: {outcome} after {result['steps']} steps, "
        f"pos_err {1000 * result['pos_err']:.1f} mm, frames {len(frames)}, "
        f"{path.stat().st_size / 1e6:.2f} MB -> {Paths(REPO_ROOT).show(path)}"
    )


if __name__ == "__main__":
    main()
