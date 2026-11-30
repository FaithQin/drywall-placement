"""The reward recomputed from observations must match the simulator's on clean episodes."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from drywall import relabel
from drywall.env import HALF_T, DrywallEnv, EnvConfig
from drywall.relabel import progress_from_obs, relabel_episode, reward_from_obs
from drywall.rollout import run_policy_episode
from drywall.scripted import ScriptedConfig, ScriptedPolicy


def test_panel_thickness_matches_the_environment():
    assert relabel.PANEL_HALF_THICKNESS == pytest.approx(HALF_T)


def test_relabel_is_pure_numpy():
    code = "import sys, drywall.relabel\nprint([m for m in sys.modules if m.split('.')[0] in ('mujoco', 'gymnasium')])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=Path(relabel.__file__).parents[1])
    assert out.stdout.strip() == "[]"


def test_progress_at_reset_matches_the_environment():
    env = DrywallEnv(EnvConfig())
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        assert progress_from_obs(obs) == pytest.approx(env._progress(), abs=1e-5)
    env.close()


def episodes(cfg: EnvConfig):
    """Scripted episodes that cover success, drops in transit, drops at the wall and timeouts."""
    env = DrywallEnv(cfg)
    runs = []
    for seed in range(6):
        runs.append(run_policy_episode(env, ScriptedPolicy(ScriptedConfig(action_noise=0.05), cfg), seed))
    for seed in range(6, 10):
        runs.append(run_policy_episode(env, ScriptedPolicy(ScriptedConfig(early_release_prob=0.1), cfg), seed))
    loose = ScriptedConfig(release_pos_tol=0.04, release_rot_tol=np.radians(8))
    for seed in range(10, 16):
        runs.append(run_policy_episode(env, ScriptedPolicy(loose, cfg), seed))
    short = DrywallEnv(EnvConfig(max_steps=12))
    runs.append(run_policy_episode(short, ScriptedPolicy(ScriptedConfig(), cfg), 16))
    env.close()
    short.close()
    return runs


@pytest.fixture(scope="module")
def clean_runs():
    return [r for r in episodes(EnvConfig()) if not (r.summary["collision"] or r.summary["force_violation"])]


def test_recomputed_reward_matches_the_simulator_on_every_step(clean_runs):
    kinds = {r.summary["failure_type"] for r in clean_runs}
    assert {"success", "dropped_in_transit"} <= kinds, kinds  # both terminal branches are exercised
    assert any(r.truncated[-1] for r in clean_runs)  # and a time limit
    cfg = EnvConfig()
    worst = 0.0
    for r in clean_runs:
        success_step = r.terminated & r.summary["success"]
        ours = relabel_episode(r.obs, r.actions, r.next_obs, r.terminated, success_step, cfg)
        worst = max(worst, float(np.max(np.abs(ours - r.rewards))))
    print(f"{len(clean_runs)} clean episodes, kinds {sorted(kinds)}, worst step error {worst:.2e}")
    assert worst < 1e-3


def test_scalar_function_agrees_with_the_episode_helper(clean_runs):
    r, cfg = clean_runs[0], EnvConfig()
    for t in range(len(r.rewards)):
        success = bool(r.terminated[t] and r.summary["success"])
        assert reward_from_obs(r.obs[t], r.actions[t], r.next_obs[t], r.terminated[t], success, cfg) == pytest.approx(
            float(r.rewards[t]), abs=1e-3)


def test_success_bonus_needs_the_step_to_be_terminal():
    """Passing the episode outcome on a non-terminal step must not pay the bonus."""
    obs = np.zeros(29, dtype=np.float32)
    obs[3:9] = [1, 0, 0, 0, 1, 0]
    obs[12:18] = [1, 0, 0, 0, 1, 0]
    obs[21:27] = [1, 0, 0, 0, 1, 0]
    a = np.zeros(7, dtype=np.float32)
    cfg = EnvConfig()
    assert reward_from_obs(obs, a, obs, False, True, cfg) == pytest.approx(-cfg.time_cost)
