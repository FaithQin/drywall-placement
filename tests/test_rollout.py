"""Rolling a policy through the environment, the failure classifier, and dataset collection."""

import numpy as np
import pytest

from drywall.env import DrywallEnv, EnvConfig
from drywall.rollout import FAILURE_TYPES, classify_failure, collect, run_policy_episode
from drywall.scripted import ScriptedConfig, ScriptedPolicy, run_episode


class Constant:
    """Always returns the same action."""

    def __init__(self, action):
        self.action = np.asarray(action, dtype=np.float32)

    def act(self, obs):
        return self.action.copy()


class SpyEnv(DrywallEnv):
    """Records every action handed to ``step``."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.sent = []

    def step(self, action):
        self.sent.append(np.array(action, dtype=np.float32))
        return super().step(action)



def test_failure_types_are_the_documented_six():
    assert FAILURE_TYPES == ("success", "no_grasp", "dropped_in_transit", "dropped_at_wall",
                             "timeout_holding", "timeout_other")


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (dict(success=True, dropped=False, ever_attached=True, attached_at_end=False, release_pos_err=0.01), "success"),
        (dict(success=False, dropped=False, ever_attached=False, attached_at_end=False, release_pos_err=None), "no_grasp"),
        (dict(success=False, dropped=True, ever_attached=True, attached_at_end=False, release_pos_err=0.50), "dropped_in_transit"),
        (dict(success=False, dropped=True, ever_attached=True, attached_at_end=False, release_pos_err=0.11), "dropped_in_transit"),
        (dict(success=False, dropped=True, ever_attached=True, attached_at_end=False, release_pos_err=0.09), "dropped_at_wall"),
        (dict(success=False, dropped=True, ever_attached=True, attached_at_end=False, release_pos_err=0.025), "dropped_at_wall"),
        (dict(success=False, dropped=False, ever_attached=True, attached_at_end=True, release_pos_err=None), "timeout_holding"),
        (dict(success=False, dropped=False, ever_attached=True, attached_at_end=False, release_pos_err=None), "timeout_other"),
    ],
)
def test_classify_failure(kwargs, expected):
    assert classify_failure(**kwargs) == expected



@pytest.fixture(scope="module")
def scripted_result():
    cfg = EnvConfig()
    env = DrywallEnv(cfg)
    result = run_policy_episode(env, ScriptedPolicy(ScriptedConfig(), cfg), seed=3)
    env.close()
    return result


def test_arrays_line_up_step_by_step(scripted_result):
    r = scripted_result
    n = r.summary["steps"]
    assert r.obs.shape == (n, 29) and r.next_obs.shape == (n, 29) and r.actions.shape == (n, 7)
    assert r.rewards.shape == r.terminated.shape == r.truncated.shape == (n,)
    np.testing.assert_array_equal(r.next_obs[:-1], r.obs[1:])
    assert r.terminated[-1] or r.truncated[-1]
    assert not np.any(r.terminated[:-1] | r.truncated[:-1])
    assert r.summary["return"] == pytest.approx(float(np.sum(r.rewards)), abs=1e-4)


def test_summary_of_a_scripted_success(scripted_result):
    s = scripted_result.summary
    assert s["success"] and not s["dropped"] and s["failure_type"] == "success"
    assert s["pos_err"] <= 0.02 and s["rot_err"] <= np.radians(5)
    assert s["seed"] == 3 and 1.5 <= s["panel_mass"] <= 2.5
    assert len(s["panel_xyz"]) == 3 and len(s["target_xyz"]) == 3
    assert s["peak_wall_force"] >= 0.0
    assert scripted_result.trace is None and scripted_result.frames is None


def test_matches_the_reference_scripted_runner():
    """The policy reset uses the same derived generator as scripted.run_episode, so results agree."""
    cfg = EnvConfig()
    env = DrywallEnv(cfg)
    policy = ScriptedPolicy(ScriptedConfig(action_noise=0.05), cfg)
    ours = run_policy_episode(env, policy, seed=11)
    ref = run_episode(env, policy, seed=11)
    env.close()
    np.testing.assert_allclose(ours.actions, ref["actions"], atol=1e-6)
    assert ours.summary["success"] == ref["success"] and ours.summary["steps"] == ref["steps"]


def test_same_seed_same_episode_including_exploration_noise():
    cfg = EnvConfig(max_steps=20)
    env = DrywallEnv(cfg)
    policy = ScriptedPolicy(ScriptedConfig(), cfg)
    a = run_policy_episode(env, policy, seed=5, explore_noise=0.2)
    b = run_policy_episode(env, policy, seed=5, explore_noise=0.2)
    c = run_policy_episode(env, policy, seed=5)
    env.close()
    np.testing.assert_array_equal(a.actions, b.actions)
    assert not np.allclose(a.actions[:, :6], c.actions[:, :6])


def test_stored_action_is_the_noisy_clipped_one_actually_sent():
    env = SpyEnv(EnvConfig(max_steps=10))
    r = run_policy_episode(env, Constant([0.9, 0, 0, 0, 0, -0.95, 1.0]), seed=0, explore_noise=0.3,
                           noise_rng=np.random.default_rng(0))
    sent = np.stack(env.sent)
    env.close()
    np.testing.assert_array_equal(r.actions, sent)
    assert np.all(np.abs(r.actions) <= 1.0)
    assert np.any(r.actions[:, 0] == 1.0)  # 0.9 plus noise hits the edge of the box at least once
    assert not np.allclose(r.actions[:, 0], 0.9)
    np.testing.assert_array_equal(r.actions[:, 6], 1.0)  # suction is never perturbed


def test_a_policy_that_never_grasps_times_out_as_no_grasp():
    env = DrywallEnv(EnvConfig(max_steps=5))
    r = run_policy_episode(env, Constant(np.zeros(7)), seed=0)
    env.close()
    assert r.truncated[-1] and r.summary["failure_type"] == "no_grasp" and r.summary["steps"] == 5


def test_early_release_in_mid_air_is_a_drop_in_transit():
    cfg = EnvConfig()
    env = DrywallEnv(cfg)
    policy = ScriptedPolicy(ScriptedConfig(early_release_prob=0.3), cfg)
    r = run_policy_episode(env, policy, seed=1)
    env.close()
    assert r.summary["dropped"] and r.terminated[-1]
    assert r.summary["failure_type"] == "dropped_in_transit"
    assert r.summary["release_pos_err"] > 0.10



class InfoSpyEnv(DrywallEnv):
    """Keeps the info dict of every step, so a test can recompute the release fields on its own."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.infos = []

    def step(self, action):
        out = super().step(action)
        self.infos.append(out[4])
        return out


def expected_release_fields(infos):
    """Contact and speed at the end of the step before the one where suction went off, from the raw infos."""
    attached = [i["attached"] for i in infos]
    for k in range(1, len(infos)):
        if attached[k - 1] and not attached[k]:
            before = infos[k - 1]
            return bool(before["wall_contact"]), float(np.linalg.norm(before["privileged"]["panel_velocity"][:3]))
    return False, None


def test_release_fields_of_a_scripted_success_match_the_step_before_release():
    cfg = EnvConfig()
    env = InfoSpyEnv(cfg)
    r = run_policy_episode(env, ScriptedPolicy(ScriptedConfig(), cfg), seed=3)
    env.close()
    s = r.summary
    assert s["success"]
    contact, speed = expected_release_fields(env.infos)
    assert s["contact_at_release"] is contact and contact  # the scripted controller presses the panel on first
    assert s["release_speed"] == pytest.approx(speed, abs=1e-12) and 0.0 <= speed < 0.05
    change = np.linalg.norm(np.diff(r.actions[:, :6], axis=0), axis=1).mean()
    assert s["mean_action_change"] == pytest.approx(float(change), rel=1e-6)


def test_a_mid_air_release_has_no_contact_and_a_moving_panel():
    cfg = EnvConfig()
    env = InfoSpyEnv(cfg)
    r = run_policy_episode(env, ScriptedPolicy(ScriptedConfig(early_release_prob=0.3), cfg), seed=1)
    env.close()
    contact, speed = expected_release_fields(env.infos)
    assert r.summary["contact_at_release"] is False and contact is False
    assert r.summary["release_speed"] == pytest.approx(speed, abs=1e-12)


def test_no_release_gives_no_contact_and_no_speed():
    env = DrywallEnv(EnvConfig(max_steps=5))
    r = run_policy_episode(env, Constant([0.2, 0, 0, 0, 0, 0, -1.0]), seed=0)
    env.close()
    s = r.summary
    assert s["contact_at_release"] is False and s["release_speed"] is None
    assert s["mean_action_change"] == 0.0  # the same action every step


def test_action_change_is_undefined_for_a_single_step_episode():
    env = DrywallEnv(EnvConfig(max_steps=1))
    r = run_policy_episode(env, Constant(np.zeros(7)), seed=0)
    env.close()
    assert r.summary["steps"] == 1 and r.summary["mean_action_change"] is None


def test_action_change_ignores_the_suction_number():
    class Alternate:
        def __init__(self):
            self.k = 0

        def act(self, obs):
            self.k += 1
            return np.array([0.3 * (self.k % 2), 0, 0, 0, 0.4 * (self.k % 2), 0, (-1.0) ** self.k], np.float32)

    env = DrywallEnv(EnvConfig(max_steps=4))
    r = run_policy_episode(env, Alternate(), seed=0)
    env.close()
    assert r.summary["mean_action_change"] == pytest.approx(0.5, rel=1e-6)  # sqrt(0.3^2 + 0.4^2) every step


def test_trace_is_concatenated_over_the_whole_episode():
    env = DrywallEnv(EnvConfig(max_steps=6, trace_hz=50))
    r = run_policy_episode(env, Constant(np.zeros(7)), seed=0)
    env.close()
    t = r.trace["t"]
    assert np.all(np.diff(t) > 0)
    assert len(t) == 6 * 5 + 1  # one sample at reset and five per 0.1 s step
    assert r.trace["T_base_tool"].shape == (len(t), 4, 4) and r.trace["attached"].shape == (len(t),)


def test_frames_are_recorded_on_request():
    env = DrywallEnv(EnvConfig(max_steps=2), render_size=(48, 64))
    r = run_policy_episode(env, Constant(np.zeros(7)), seed=0, record_frames=True)
    env.close()
    assert len(r.frames) == 3 and r.frames[0].shape == (48, 64, 3)



def test_collect_builds_a_valid_dataset_with_its_provenance():
    cfg = EnvConfig(max_steps=40)
    ds, summaries = collect(cfg, lambda: ScriptedPolicy(ScriptedConfig(action_noise=0.05), cfg), [7, 8, 9],
                            explore_noise=0.0, source="scripted_test")
    ds.validate()
    assert ds.num_episodes == 3 and len(summaries) == 3
    assert ds.meta["source"] == "scripted_test" and ds.meta["seeds"] == [7, 8, 9]
    assert ds.meta["env_cfg"]["max_steps"] == 40
    assert [s["seed"] for s in ds.meta["episodes"]] == [7, 8, 9]
    np.testing.assert_array_equal(ds.episode_success, [s["success"] for s in summaries])



def test_trace_carries_the_suction_command_of_each_step():
    cfg = EnvConfig(trace_hz=50)
    env = DrywallEnv(cfg)
    r = run_policy_episode(env, ScriptedPolicy(ScriptedConfig(), cfg), seed=2)
    env.close()
    cmd = r.trace["suction_cmd"]
    assert cmd.dtype == bool and cmd.shape == r.trace["t"].shape
    assert not cmd[0]  # nothing commanded at reset
    np.testing.assert_array_equal(cmd[1:], np.repeat(r.actions[:, 6] > 0, 5))  # five samples per step at 50 Hz


@pytest.mark.slow
def test_converted_demos_replay_open_loop_and_place_the_panel():
    """Achieved-motion labels from synthetic handheld demos, sent back to the robot without feedback."""
    from drywall import demos

    cfg = EnvConfig(trace_hz=50)
    env = DrywallEnv(cfg)
    replay_env = DrywallEnv(EnvConfig())
    policy = ScriptedPolicy(ScriptedConfig(action_noise=0.03, speed=0.8), cfg)
    placed = 0
    for seed in range(1000, 1010):
        r = run_policy_episode(env, policy, seed)
        assert r.summary["success"]
        raw = demos.synthesize_raw(r.trace, r.T_base_target, True, 0, np.random.default_rng([seed, 3]))
        ep = demos.convert_episode(raw, r.T_base_target)
        replay_env.reset(seed=seed)
        for a in ep.actions:
            _, _, terminated, truncated, info = replay_env.step(a)
            if terminated or truncated:
                break
        placed += info["success"]
    env.close()
    replay_env.close()
    print(f"open-loop replay placed {placed} of 10")
    assert placed >= 9
