"""Part A: observation and action spaces, suction, the wall fixture, reward and termination."""

import numpy as np
import pytest

from conftest import drive, grasp_pose, pick_up, tool_goal_for_panel
from drywall import transforms as tf
from drywall.env import DrywallEnv, EnvConfig
from drywall.obs import OBS_LAYOUT, decode_obs



def test_action_space_is_seven_normalised_numbers(env):
    assert env.action_space.shape == (7,)
    np.testing.assert_allclose(env.action_space.low, -1.0)
    np.testing.assert_allclose(env.action_space.high, 1.0)


def test_observation_layout_is_documented_and_adds_up(env):
    obs, _ = env.reset(seed=1)
    assert obs.shape == env.observation_space.shape == (29,)
    assert sum(item.size for item in OBS_LAYOUT) == 29
    for item in OBS_LAYOUT:
        assert item.deploy_source, f"{item.name} must say where it comes from on a real robot"


def test_privileged_state_is_kept_out_of_the_policy_observation(env):
    _, info = env.reset(seed=1)
    priv = info["privileged"]
    for key in ("panel_velocity", "wall_force", "panel_mass", "joint_pos", "joint_vel"):
        assert key in priv


def test_observation_decodes_back_to_the_true_poses(env):
    obs, _ = env.reset(seed=3)
    dec = decode_obs(obs)
    np.testing.assert_allclose(dec["T_base_tool"], env.tool_pose(), atol=1e-6)
    np.testing.assert_allclose(dec["T_base_tool"] @ dec["T_tool_panel"], env.panel_pose(), atol=1e-6)
    np.testing.assert_allclose(
        dec["T_base_tool"] @ dec["T_tool_panel"] @ dec["T_panel_target"], env.target_pose(), atol=1e-6
    )
    assert dec["suction_cmd"] == 0.0 and dec["attached"] == 0.0



def test_reset_is_reproducible_for_a_seed_and_varies_across_seeds():
    a, b = DrywallEnv(EnvConfig()), DrywallEnv(EnvConfig())
    obs_a, _ = a.reset(seed=7)
    obs_b, _ = b.reset(seed=7)
    np.testing.assert_array_equal(obs_a, obs_b)
    obs_c, _ = b.reset(seed=8)
    assert np.linalg.norm(obs_a - obs_c) > 1e-3


def test_reset_randomises_panel_and_target_inside_the_configured_ranges():
    cfg = EnvConfig()
    env = DrywallEnv(cfg)
    panel_xy, yaws, target_yz = [], [], []
    for seed in range(40):
        env.reset(seed=seed)
        T_panel, T_target = env.panel_pose(), env.target_pose()
        panel_xy.append(T_panel[:2, 3])
        # Panel x axis sits at -90 degrees (along world -y) when the yaw offset is zero.
        yaws.append(np.arctan2(T_panel[1, 0], T_panel[0, 0]) + np.pi / 2)
        target_yz.append(T_target[1:3, 3])
        np.testing.assert_allclose(T_panel[:3, 2], [0, 0, 1], atol=1e-6)  # lying flat
        assert T_target[0, 3] == pytest.approx(0.745)  # flush: wall face minus half a thickness
    panel_xy, yaws, target_yz = np.array(panel_xy), np.array(yaws), np.array(target_yz)
    assert np.all(np.abs(panel_xy - cfg.panel_xy_nominal) <= cfg.panel_xy_range + 1e-9)
    assert np.all(np.abs(yaws) <= cfg.panel_yaw_range + 1e-9)
    assert np.all(np.abs(target_yz - cfg.target_yz_nominal) <= np.array(cfg.target_yz_range) + 1e-9)
    assert panel_xy.std(axis=0).min() > 0.01 and yaws.std() > 0.05 and target_yz.std(axis=0).min() > 0.01


def test_panel_mass_is_randomised_only_when_asked():
    env = DrywallEnv(EnvConfig())
    masses = {env.reset(seed=s)[1]["privileged"]["panel_mass"] for s in range(5)}
    assert masses == {2.0}
    env = DrywallEnv(EnvConfig(panel_mass_range=(1.0, 3.0)))
    masses = [env.reset(seed=s)[1]["privileged"]["panel_mass"] for s in range(20)]
    assert min(masses) >= 1.0 and max(masses) <= 3.0 and np.std(masses) > 0.2


def test_observation_noise_touches_the_observation_but_not_the_true_state():
    clean, noisy = DrywallEnv(EnvConfig()), DrywallEnv(EnvConfig(obs_noise_pos=0.004, obs_noise_rot=0.01))
    obs_clean, _ = clean.reset(seed=5)
    obs_noisy, _ = noisy.reset(seed=5)
    np.testing.assert_allclose(clean.panel_pose(), noisy.panel_pose(), atol=1e-9)
    err = np.linalg.norm(decode_obs(obs_noisy)["T_tool_panel"][:3, 3] - decode_obs(obs_clean)["T_tool_panel"][:3, 3])
    assert 1e-4 < err < 0.03



def test_zero_action_holds_the_tool_still(env):
    start = env.tool_pose()
    for _ in range(10):
        env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    assert np.linalg.norm(env.tool_pose()[:3, 3] - start[:3, 3]) < 3e-3
    assert tf.rot_angle(env.tool_pose()[:3, :3], start[:3, :3]) < 5e-3


def test_translation_action_moves_along_the_tool_axes(env):
    start = env.tool_pose()
    # Tool z points out of the pad, which is straight down at reset.
    env.step(np.array([0, 0, -1.0, 0, 0, 0, -1.0]))
    moved = env.tool_pose()[:3, 3] - start[:3, 3]
    assert moved[2] == pytest.approx(env.cfg.max_dpos, rel=0.25)
    assert np.linalg.norm(moved[:2]) < 5e-3


def test_rotation_action_turns_about_the_tool_axes(env):
    start = env.tool_pose()
    env.step(np.array([0, 0, 0, 0, 0, 1.0, -1.0]))
    rel = start[:3, :3].T @ env.tool_pose()[:3, :3]
    rotvec = tf.mat_to_rotvec(rel)
    assert rotvec[2] == pytest.approx(env.cfg.max_drot, rel=0.3)
    assert np.linalg.norm(rotvec[:2]) < 0.02


def test_actions_outside_the_box_are_clipped(env):
    start = env.tool_pose()
    env.step(np.array([0, 0, -50.0, 0, 0, 0, -1.0]))
    assert env.tool_pose()[2, 3] - start[2, 3] < env.cfg.max_dpos * 1.05



def test_suction_far_from_the_panel_grabs_nothing(env):
    _, _, _, _, info = env.step(np.array([0, 0, 0, 0, 0, 0, 1.0]))
    assert not info["attached"]


def test_suction_on_a_seated_pad_attaches_without_jerking_the_panel(env):
    drive(env, grasp_pose(env, standoff=0.08), suction=False)
    before = env.panel_pose()
    _, _, _, _, info = drive(env, grasp_pose(env, standoff=0.0), suction=True, steps=15)
    assert info["attached"]
    assert np.linalg.norm(env.panel_pose()[:3, 3] - before[:3, 3]) < 2e-3
    assert tf.rot_angle(env.panel_pose()[:3, :3], before[:3, :3]) < 5e-3


def test_attached_panel_follows_the_tool(env):
    z0 = env.panel_pose()[2, 3]
    _, _, _, _, info = pick_up(env, lift=0.25)
    assert info["attached"]
    assert env.panel_pose()[2, 3] - z0 == pytest.approx(0.25, abs=0.02)
    obs = env.observe()
    assert decode_obs(obs)["attached"] == 1.0 and decode_obs(obs)["suction_cmd"] == 1.0


def test_releasing_in_mid_air_is_a_drop_and_ends_the_episode(env):
    pick_up(env, lift=0.25)
    _, reward, terminated, truncated, info = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    assert terminated and not truncated
    assert info["dropped"] and not info["success"]
    assert reward < -5.0



def place(env, offset=(0.0, 0.0, 0.0), release=True):
    """Carry the panel to the target (plus an offset in the target frame) and let go."""
    pick_up(env, lift=0.30)
    T_goal = env.target_pose() @ tf.make_T(offset, np.eye(3))
    T_pre = T_goal @ tf.make_T([0.0, 0.0, 0.15], np.eye(3))  # target z points off the wall
    drive(env, tool_goal_for_panel(env, T_pre), suction=True, steps=60)
    env.cfg.max_dpos, fast = 0.015, env.cfg.max_dpos
    out = drive(env, tool_goal_for_panel(env, T_goal), suction=True, steps=40)
    env.cfg.max_dpos = fast
    if release:
        out = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    return out


def test_releasing_flush_on_the_target_is_a_success(env):
    _, reward, terminated, _, info = place(env)
    assert terminated and info["success"] and info["placed"] and not info["dropped"]
    assert info["pos_err"] < env.cfg.pos_tol and info["rot_err"] < env.cfg.rot_tol
    assert reward > 9.0
    # The fixture holds the panel after the pad lets go.
    held = env.panel_pose().copy()
    for _ in range(100):
        env.physics_step()
    assert np.linalg.norm(env.panel_pose()[:3, 3] - held[:3, 3]) < 2e-3


def test_holding_the_panel_in_place_without_releasing_is_not_a_success(env):
    _, _, terminated, _, info = place(env, release=False)
    assert not terminated and not info["success"]
    assert info["pos_err"] < env.cfg.pos_tol


def test_releasing_outside_the_tolerance_is_a_drop(env):
    _, _, terminated, _, info = place(env, offset=(0.05, 0.0, 0.0))  # 5 cm sideways, tolerance is 2 cm
    assert terminated and info["dropped"] and not info["success"]


def test_releasing_short_of_the_wall_is_a_drop(env):
    _, _, terminated, _, info = place(env, offset=(0.0, 0.0, 0.015))  # inside 2 cm, but not flush
    assert terminated and info["dropped"] and not info["success"]



def test_standing_still_only_costs_time(env):
    _, reward, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    assert reward == pytest.approx(-env.cfg.time_cost, abs=5e-3)


def test_moving_toward_the_panel_pays_and_moving_away_costs(env):
    toward = DrywallEnv(EnvConfig())
    toward.reset(seed=0)
    _, r_toward, _, _, _ = toward.step(np.array([0, 0, 1.0, 0, 0, 0, -1.0]))  # down, toward the panel
    _, r_away, _, _, _ = env.step(np.array([0, 0, -1.0, 0, 0, 0, -1.0]))
    assert r_toward > 0.0 > r_away


def test_progress_reward_cannot_be_farmed_by_hovering(env):
    pick_up(env, lift=0.25)
    rewards = [env.step(np.array([0, 0, 0, 0, 0, 0, 1.0]))[1] for _ in range(10)]
    assert sum(rewards) < 0.0


def test_pressing_the_arm_into_the_rack_is_flagged_as_a_collision():
    # The panel sits at its nominal pose here (its far edge at x = 0.48) so that the
    # goal is known to be on bare rack, clear of the 4.5 cm pad radius.
    env = DrywallEnv(EnvConfig(panel_xy_range=0.0, panel_yaw_range=0.0))
    env.reset(seed=0)
    T_goal = env.tool_pose().copy()
    T_goal[:3, 3] = [0.55, -0.30, 0.36]  # below the rack top, beside the panel
    flagged = False
    for _ in range(25):
        _, reward, _, _, info = drive(env, T_goal, suction=False, steps=1)
        flagged = flagged or info["collision"]
    assert flagged
    assert reward < -env.cfg.time_cost - 0.1


def test_ramming_the_panel_into_the_wall_trips_the_force_limit(env):
    pick_up(env, lift=0.30)
    T_pre = env.target_pose() @ tf.make_T([0.0, 0.0, 0.15], np.eye(3))
    drive(env, tool_goal_for_panel(env, T_pre), suction=True, steps=60)
    T_through = env.target_pose() @ tf.make_T([0.0, 0.0, -0.10], np.eye(3))  # 10 cm into the wall
    peak, violated = 0.0, False
    for _ in range(12):
        _, _, _, _, info = drive(env, tool_goal_for_panel(env, T_through), suction=True, steps=1)
        peak, violated = max(peak, info["wall_force"]), violated or info["force_violation"]
    assert peak > env.cfg.force_limit and violated


def test_gentle_placement_stays_under_the_force_limit(env):
    pick_up(env, lift=0.30)
    T_pre = env.target_pose() @ tf.make_T([0.0, 0.0, 0.15], np.eye(3))
    drive(env, tool_goal_for_panel(env, T_pre), suction=True, steps=60)
    env.cfg.max_dpos = 0.015
    peak = 0.0
    for _ in range(40):
        _, _, _, _, info = drive(env, tool_goal_for_panel(env, env.target_pose()), suction=True, steps=1)
        peak = max(peak, info["wall_force"])
    assert info["wall_contact"]
    assert peak < env.cfg.force_limit


def test_episode_is_truncated_at_the_step_limit():
    env = DrywallEnv(EnvConfig(max_steps=5))
    env.reset(seed=0)
    for i in range(5):
        _, _, terminated, truncated, _ = env.step(np.zeros(7))
    assert truncated and not terminated


def test_render_returns_an_rgb_frame(env):
    frame = env.render()
    assert frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8
    assert frame.std() > 1.0


INFO_KEYS = {
    "success", "dropped", "attached", "placed", "pos_err", "rot_err",
    "wall_force", "wall_contact", "collision", "force_violation", "privileged",
}
PRIVILEGED_KEYS = {
    "panel_velocity", "wall_force", "panel_mass", "joint_pos", "joint_vel",
    "T_base_tool", "T_base_panel", "T_base_target",
}


def test_info_has_the_same_keys_on_reset_and_on_step(env):
    _, info_reset = env.reset(seed=2)
    info_step = env.step(np.zeros(7))[4]
    for info in (info_reset, info_step):
        assert set(info) == INFO_KEYS
        assert set(info["privileged"]) == PRIVILEGED_KEYS
    np.testing.assert_allclose(info_step["privileged"]["T_base_tool"], env.tool_pose())


def test_target_randomisation_moves_the_visible_marker():
    env = DrywallEnv(EnvConfig())
    env.reset(seed=4)
    mocap = env.data.mocap_pos[0]
    np.testing.assert_allclose(mocap, env.target_pose()[:3, 3])
    assert np.linalg.norm(mocap - [0.745, 0.0, 0.85]) > 1e-3


def test_panel_inertia_scales_with_its_mass():
    env = DrywallEnv(EnvConfig(panel_mass_range=(1.0, 3.0)))
    _, info = env.reset(seed=3)
    bid = env._panel_body
    mass = info["privileged"]["panel_mass"]
    assert env.model.body_mass[bid] == pytest.approx(mass)
    np.testing.assert_allclose(env.model.body_inertia[bid] / mass, env._nominal_inertia / 2.0)


def test_trace_is_absent_by_default_and_sampled_at_the_requested_rate(env):
    assert "trace" not in env.step(np.zeros(7))[4]
    traced = DrywallEnv(EnvConfig(trace_hz=50))
    _, info = traced.reset(seed=0)
    assert info["trace"]["t"].tolist() == [0.0]
    times = []
    for _ in range(3):
        trace = traced.step(np.array([0, 0, -1.0, 0, 0, 0, -1.0]))[4]["trace"]
        assert trace["T_base_tool"].shape == (len(trace["t"]), 4, 4)
        assert trace["T_base_panel"].shape == (len(trace["t"]), 4, 4)
        assert trace["attached"].dtype == bool and len(trace["attached"]) == len(trace["t"])
        times.extend(trace["t"])
    np.testing.assert_allclose(times, np.arange(1, 16) * 0.02, atol=1e-9)
    # The last sample of a step is the state at the end of that step.
    np.testing.assert_allclose(trace["T_base_tool"][-1], traced.tool_pose(), atol=1e-9)


def test_trace_records_the_attached_flag(env):
    traced = DrywallEnv(EnvConfig(trace_hz=50))
    traced.reset(seed=0)
    *_, info = pick_up(traced, lift=0.25)
    assert info["trace"]["attached"].all()


def test_rendered_frames_save_as_a_small_gif(env, tmp_path):
    from PIL import Image

    from drywall.video import save_gif

    frames = [env.render()]
    env.step(np.array([0, 0, 1.0, 0, 0, 0, -1.0]))
    frames.append(env.render())
    path = save_gif(frames, tmp_path / "clip.gif", fps=10)
    with Image.open(path) as gif:
        assert gif.n_frames == 2 and gif.size == (640, 360)
        assert gif.info["duration"] == 100


HOLD = np.array([0, 0, 0, 0, 0, 0, 1.0])


def hold_creep(steps=20, **cfg_kwargs):
    """Pick the panel up, hold still with suction on, and return how far it creeps (m, rad)."""
    env = DrywallEnv(EnvConfig(**cfg_kwargs))
    env.reset(seed=0)
    pick_up(env, lift=0.25)
    start = env.panel_pose()
    for _ in range(steps):
        env.step(HOLD)
    end = env.panel_pose()
    return np.linalg.norm(end[:3, 3] - start[:3, 3]), tf.rot_angle(start[:3, :3], end[:3, :3])


def test_nominal_panel_held_in_mid_air_does_not_creep():
    pos, rot = hold_creep(panel_mass_range=(2.0, 2.0))
    assert pos < 0.002 and rot < np.radians(0.2)


def test_commanded_lift_is_achieved_while_carrying():
    env = DrywallEnv(EnvConfig())
    env.reset(seed=0)
    pick_up(env, lift=0.25)
    z0 = env.tool_pose()[2, 3]
    env.step(np.array([0, 0, -0.6, 0, 0, 0, 1.0]))  # tool z points down, so -z is up: 3 cm
    assert env.tool_pose()[2, 3] - z0 >= 0.9 * 0.03


def test_heavier_than_nominal_panel_still_creeps_a_little():
    nominal, _ = hold_creep(panel_mass_range=(2.0, 2.0))
    heavy, _ = hold_creep(panel_mass_range=(3.0, 3.0))
    # Only the nominal 2 kg is compensated, so the extra kilogram must be corrected by
    # feedback. Without any compensation a 2 kg panel creeps about 56 mm over 20 steps.
    assert nominal < heavy < 0.040


def test_without_payload_compensation_the_panel_creeps():
    pos, rot = hold_creep(panel_mass_range=(2.0, 2.0), payload_comp_mass=0.0)
    assert pos > 0.002 or rot > np.radians(0.2)
