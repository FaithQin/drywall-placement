"""The scripted demonstrator: memoryless, inside the action box, and good enough to learn from."""

import numpy as np
import pytest

from drywall import controller as ctl
from drywall.env import DrywallEnv, EnvConfig
from drywall.scripted import ScriptedConfig, ScriptedPolicy, run_episode

SEEDS = range(50)


def rollouts(env_cfg=None, cfg=None, seeds=SEEDS):
    env_cfg = env_cfg or EnvConfig()
    env, policy = DrywallEnv(env_cfg), ScriptedPolicy(cfg or ScriptedConfig(), env_cfg)
    return [run_episode(env, policy, seed) for seed in seeds]


def success_rate(results) -> float:
    return float(np.mean([r["success"] for r in results]))


def test_same_observation_gives_the_same_action():
    env_cfg = EnvConfig()
    env, policy = DrywallEnv(env_cfg), ScriptedPolicy(ScriptedConfig(), env_cfg)
    obs, _ = env.reset(seed=0)
    policy.reset(np.random.default_rng(0))
    np.testing.assert_array_equal(policy.act(obs), policy.act(obs))


def test_act_keeps_no_state_between_steps():
    env_cfg = EnvConfig()
    env = DrywallEnv(env_cfg)
    obs_a, _ = env.reset(seed=0)
    obs_b = env.step(np.array([0, 0, 1.0, 0, 0, 0, -1.0]))[0]
    seen, fresh = ScriptedPolicy(ScriptedConfig(), env_cfg), ScriptedPolicy(ScriptedConfig(), env_cfg)
    seen.reset(np.random.default_rng(3))
    fresh.reset(np.random.default_rng(3))
    seen.act(obs_a)
    np.testing.assert_array_equal(seen.act(obs_b), fresh.act(obs_b))


def test_actions_stay_inside_the_box_even_with_noise():
    results = rollouts(cfg=ScriptedConfig(action_noise=0.4), seeds=range(3))
    actions = np.concatenate([r["actions"] for r in results])
    assert actions.shape[1] == 7
    assert np.all(np.abs(actions) <= 1.0)


@pytest.mark.slow
def test_default_scripted_policy_places_the_panel_reliably():
    results = rollouts()
    assert success_rate(results) >= 0.95
    for r in results:
        if r["success"]:
            assert r["pos_err"] < EnvConfig().pos_tol and r["rot_err"] < EnvConfig().rot_tol
    clean = [not (r["collision"] or r["force_violation"]) for r in results]
    assert np.mean(clean) >= 0.90


@pytest.mark.slow
def test_scripted_policy_copes_with_mass_and_observation_noise():
    env_cfg = EnvConfig(panel_mass_range=(1.0, 3.0), obs_noise_pos=0.002, obs_noise_rot=0.005)
    assert success_rate(rollouts(env_cfg)) >= 0.85


@pytest.mark.slow
@pytest.mark.parametrize("cfg", [ScriptedConfig(action_noise=0.4), ScriptedConfig(early_release_prob=0.02)])
def test_noise_knobs_produce_failures_on_purpose(cfg):
    seeds = range(20)
    assert success_rate(rollouts(cfg=cfg, seeds=seeds)) <= success_rate(rollouts(seeds=seeds)) - 0.15


def achieved_labels(env, policy, seed):
    """Run the policy and label each step with the motion it achieved, as demo conversion does."""
    obs, _ = env.reset(seed=seed)
    policy.reset(np.random.default_rng([seed, 1]))
    poses, labels, attached = [env.tool_pose()], [], []
    while True:
        action = policy.act(obs)
        obs, _, terminated, truncated, info = env.step(action)
        poses.append(env.tool_pose())
        dpos, drot = ctl.delta_between(poses[-2], poses[-1])
        motion = np.concatenate([dpos / env.cfg.max_dpos, drot / env.cfg.max_drot])
        labels.append(np.concatenate([np.clip(motion, -1.0, 1.0), [action[6]]]))
        attached.append(info["attached"])
        if terminated or truncated:
            return np.array(poses), np.array(labels), np.array(attached), info["success"]


def replay(env, seed, labels):
    """Replay labels open loop from the same reset. Returns tool poses, attach flags and success."""
    env.reset(seed=seed)
    poses, attached, success = [env.tool_pose()], [], False
    for label in labels:
        _, _, terminated, truncated, info = env.step(label)
        poses.append(env.tool_pose())
        attached.append(info["attached"])
        success = info["success"]
        if terminated or truncated:
            break
    return np.array(poses), np.array(attached), success


@pytest.mark.slow
def test_achieved_motion_labels_replay_to_the_same_grasp():
    env_cfg = EnvConfig()
    env, policy = DrywallEnv(env_cfg), ScriptedPolicy(ScriptedConfig(), env_cfg)
    for seed in range(10):
        poses, labels, attached, _ = achieved_labels(env, policy, seed)
        first_attach = int(np.argmax(attached))  # step index whose end state is attached
        replayed, replay_attached, _ = replay(env, seed, labels)
        n = min(first_attach + 2, len(replayed))
        deviation = np.linalg.norm(replayed[:n, :3, 3] - poses[:n, :3, 3], axis=1)
        assert deviation.max() < 0.015, (seed, deviation.max())
        assert replay_attached.any(), seed


def contact_at_release(env, policy, seed):
    """Run one episode. Returns success, wall contact on the release step or the one before, peak force."""
    obs, _ = env.reset(seed=seed)
    policy.reset(np.random.default_rng([seed, 1]))
    contacts, peak = [], 0.0
    while True:
        obs, _, terminated, truncated, info = env.step(policy.act(obs))
        contacts.append(info["wall_contact"])
        peak = max(peak, info["wall_force"])
        if terminated or truncated:
            return info["success"], any(contacts[-2:]), peak


@pytest.mark.slow
def test_default_placement_makes_light_contact_with_the_wall():
    env_cfg = EnvConfig()
    env, policy = DrywallEnv(env_cfg), ScriptedPolicy(ScriptedConfig(), env_cfg)
    results = [contact_at_release(env, policy, seed) for seed in SEEDS]
    placed = [(contact, peak) for success, contact, peak in results if success]
    assert np.mean([contact for contact, _ in placed]) >= 0.90
    assert all(peak < 0.5 * env_cfg.force_limit for _, peak in placed)
