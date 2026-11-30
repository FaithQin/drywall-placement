"""Raw handheld demonstrations and their conversion to robot training data."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from drywall import controller as ctl
from drywall import demos
from drywall import transforms as tf
from drywall.obs import decode_obs

REPO = Path(__file__).resolve().parents[1]

# A wall target in the robot base frame, like scene.target_rotation() at a plausible spot.
T_BASE_TARGET = tf.make_T([0.745, 0.0, 0.85], np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float).T)
DOWN = tf.rot_x(np.pi)  # tool z pointing at the floor


def random_rigid(rng, offset=2.0):
    return tf.make_T(rng.uniform(-offset, offset, 3), tf.rotvec_to_mat(rng.normal(size=3)))


def jittered_times(duration, rng, hz=50.0, jitter=0.002):
    t = np.linspace(0.0, duration, int(round(duration * hz)) + 1)
    t[1:-1] += rng.uniform(-jitter, jitter, len(t) - 2)
    return t


def make_demo(T_world_base, t, tool_fn, width_fn=None, panel_fn=None, success=True, episode_id=0):
    """A raw demo from analytic base-frame functions of time, re-expressed in a world frame."""
    T_tool = np.stack([T_world_base @ tool_fn(s) for s in t])
    panel = panel_fn or (lambda s: tf.make_T([0.35, -0.45, 0.405], tf.rot_z(0.3)))
    T_panel = np.stack([T_world_base @ panel(s) for s in t])
    width = np.array([0.08 if width_fn is None else width_fn(s) for s in t])
    return demos.RawDemo(
        t=t,
        T_world_tool=T_tool,
        gripper_width=width,
        T_world_panel=T_panel,
        T_world_target=T_world_base @ T_BASE_TARGET,
        success=success,
        episode_id=episode_id,
    )


def gentle_tool(s):
    """Slow curved motion inside the workspace: about 0.1 m/s and 0.4 rad/s."""
    p = np.array([0.40 + 0.08 * s, -0.30 + 0.05 * np.sin(s), 0.60 + 0.03 * s])
    return tf.make_T(p, DOWN @ tf.rotvec_to_mat([0.2 * s, -0.1 * s, 0.3 * s]))



def test_demos_module_is_pure_numpy():
    code = "\n".join(
        [
            "import sys, drywall.cartesian, drywall.demos",
            "bad = [m for m in ('mujoco', 'drywall.env', 'drywall.scene', 'drywall.controller') if m in sys.modules]",
            "assert not bad, bad",
        ]
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_demos_and_controller_share_the_pure_pose_helpers():
    from drywall import cartesian

    for name in ("apply_delta", "delta_between", "WORKSPACE_LOW", "WORKSPACE_HIGH"):
        assert getattr(demos, name) is getattr(cartesian, name), name
    for name in ("apply_delta", "delta_between", "clip_norm", "clamp_to_workspace", "WORKSPACE_LOW", "WORKSPACE_HIGH"):
        assert getattr(ctl, name) is getattr(cartesian, name), name
    cfg = demos.ConversionConfig()
    np.testing.assert_array_equal(cfg.workspace_low, cartesian.WORKSPACE_LOW)
    np.testing.assert_array_equal(cfg.workspace_high, cartesian.WORKSPACE_HIGH)



def test_conversion_does_not_depend_on_the_world_frame():
    rng = np.random.default_rng(1)
    t = jittered_times(3.0, rng)
    width = lambda s: 0.08 if s < 1.2 else 0.0
    a = make_demo(random_rigid(rng), t, gentle_tool, width)
    G = random_rigid(rng)
    b = replace(
        a,
        T_world_tool=G @ a.T_world_tool,
        T_world_panel=G @ a.T_world_panel,
        T_world_target=G @ a.T_world_target,
    )
    cfg = demos.ConversionConfig()
    ea, eb = demos.convert_episode(a, T_BASE_TARGET, cfg), demos.convert_episode(b, T_BASE_TARGET, cfg)
    np.testing.assert_allclose(ea.obs, eb.obs, atol=1e-6)
    np.testing.assert_allclose(ea.actions, eb.actions, atol=1e-6)


def test_frame_alignment_puts_the_tool_back_in_the_base_frame():
    rng = np.random.default_rng(2)
    demo = make_demo(random_rigid(rng), jittered_times(2.0, rng, jitter=0.0), gentle_tool)
    ep = demos.convert_episode(demo, T_BASE_TARGET, demos.ConversionConfig())
    for k, s in enumerate(np.append(ep.t, ep.t[-1] + 0.1)):
        np.testing.assert_allclose(ep.T_base_tool[k], gentle_tool(s), atol=1e-4)



def test_resampling_a_constant_velocity_line_gives_even_points():
    rng = np.random.default_rng(3)
    t = jittered_times(2.0, rng)
    p0, v = np.array([0.4, -0.2, 0.6]), np.array([0.05, -0.02, 0.03])
    T = np.stack([tf.make_T(p0 + v * s, np.eye(3)) for s in t])
    t_new = np.arange(0.0, 2.0 + 1e-9, 0.1)
    out = demos.resample_poses(t, T, t_new)
    np.testing.assert_allclose(out[:, :3, 3], p0 + np.outer(t_new, v), atol=1e-9)


def test_resampling_a_constant_rotation_rate_gives_even_angles():
    rng = np.random.default_rng(4)
    t = jittered_times(2.0, rng)
    w = 0.7  # rad/s about a fixed tilted axis
    axis = np.array([1.0, 2.0, -0.5]) / np.linalg.norm([1.0, 2.0, -0.5])
    R0 = tf.rotvec_to_mat([0.3, -1.0, 2.0])
    T = np.stack([tf.make_T(np.zeros(3), R0 @ tf.rotvec_to_mat(axis * w * s)) for s in t])
    t_new = np.arange(0.0, 2.0 + 1e-9, 0.1)
    out = demos.resample_poses(t, T, t_new)
    for k, s in enumerate(t_new):
        R = out[k, :3, :3]
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-9)
        np.testing.assert_allclose(tf.mat_to_rotvec(R0.T @ R), axis * w * s, atol=1e-9)
    steps = [tf.rot_angle(out[k, :3, :3], out[k + 1, :3, :3]) for k in range(len(t_new) - 1)]
    np.testing.assert_allclose(steps, w * 0.1, atol=1e-9)



def test_actions_round_trip_through_apply_delta():
    rng = np.random.default_rng(5)
    demo = make_demo(random_rigid(rng), jittered_times(3.0, rng), gentle_tool)
    cfg = demos.ConversionConfig()
    ep = demos.convert_episode(demo, T_BASE_TARGET, cfg)
    assert ep.n_action_clipped == 0 and ep.n_workspace_clamped == 0
    for k, a in enumerate(ep.actions.astype(float)):
        T_next = ctl.apply_delta(ep.T_base_tool[k], a[:3] * cfg.max_dpos, a[3:6] * cfg.max_drot)
        np.testing.assert_allclose(T_next, ep.T_base_tool[k + 1], atol=1e-6)


def test_moving_down_with_the_tool_pointing_down_is_positive_tool_z():
    rng = np.random.default_rng(6)
    tool = lambda s: tf.make_T([0.4, -0.3, 0.8 - 0.2 * s], DOWN)  # 0.2 m/s straight down
    demo = make_demo(random_rigid(rng), jittered_times(1.0, rng), tool)
    cfg = demos.ConversionConfig()
    ep = demos.convert_episode(demo, T_BASE_TARGET, cfg)
    np.testing.assert_allclose(ep.actions[:, 2], 0.02 / cfg.max_dpos, atol=1e-5)
    np.testing.assert_allclose(ep.actions[:, :2], 0.0, atol=1e-5)
    np.testing.assert_allclose(ep.actions[:, 3:6], 0.0, atol=1e-5)



def test_width_threshold_drives_suction_and_attached_flags():
    rng = np.random.default_rng(7)
    # Width ramps from open to closed and crosses 0.04 at t = 0.45 s.
    width = lambda s: float(np.clip(0.08 * (0.5 - s) / 0.1, 0.0, 0.08)) if s > 0.4 else 0.08
    demo = make_demo(random_rigid(rng), jittered_times(1.5, rng, jitter=0.0), gentle_tool, width)
    ep = demos.convert_episode(demo, T_BASE_TARGET, demos.ConversionConfig())
    suction = ep.actions[:, 6]
    assert list(suction[:4]) == [-1, -1, -1, -1]
    assert np.all(suction[4:] == 1)
    attached = ep.obs[:, 28]
    assert np.all(attached[:5] == 0) and np.all(attached[5:] == 1)
    np.testing.assert_array_equal(attached[1:], (suction[:-1] > 0).astype(np.float32))
    suction_cmd = ep.obs[:, 27]
    assert suction_cmd[0] == 0
    np.testing.assert_array_equal(suction_cmd[1:], (suction[:-1] > 0).astype(np.float32))



def test_a_fast_segment_is_clipped_and_counted():
    rng = np.random.default_rng(8)
    # 1 m/s along base x between t = 1.0 and 1.2 s, slow elsewhere.
    def tool(s):
        x = 0.35 + 0.02 * s + 1.0 * np.clip(s - 1.0, 0.0, 0.2)
        return tf.make_T([x, -0.3, 0.6], DOWN)

    demo = make_demo(random_rigid(rng), jittered_times(3.0, rng, jitter=0.0), tool)
    ep = demos.convert_episode(demo, T_BASE_TARGET, demos.ConversionConfig())
    assert ep.n_action_clipped == 2
    assert np.all(np.abs(ep.actions) <= 1.0)
    assert ep.touched_fraction == pytest.approx(2 / len(ep.t))
    assert ep.kept


def test_a_few_percent_over_the_box_is_clipped_but_not_counted():
    """A label of 1.03 is trimmed to 1 without counting, a label of 1.2 is trimmed and counted."""
    rng = np.random.default_rng(12)
    # Slow drift along base y. One step at 1.03 times the step limit along x, and later one at 1.2 times.
    def tool(s):
        x = 0.35 + 0.515 * np.clip(s - 1.0, 0.0, 0.1) + 0.6 * np.clip(s - 2.0, 0.0, 0.1)
        return tf.make_T([x, -0.3 + 0.02 * s, 0.6], DOWN)

    demo = make_demo(random_rigid(rng), jittered_times(3.0, rng, jitter=0.0), tool)
    cfg = demos.ConversionConfig()
    assert cfg.clip_tolerance == 0.05
    ep = demos.convert_episode(demo, T_BASE_TARGET, cfg)
    peak = np.max(np.abs(ep.actions[:, :3]), axis=1)
    assert np.sum(peak == 1.0) == 2  # both fast steps are clipped to the box
    assert ep.n_action_clipped == 1  # only the 1.2 step counts as one the robot could not make
    assert ep.touched_fraction == pytest.approx(1 / len(ep.t))
    strict = demos.convert_episode(demo, T_BASE_TARGET, replace(cfg, clip_tolerance=0.0))
    assert strict.n_action_clipped == 2


def test_an_episode_mostly_outside_the_workspace_is_dropped():
    rng = np.random.default_rng(9)
    tool = lambda s: tf.make_T([0.4, -0.3, 0.10 + 0.05 * s], DOWN)  # below the 0.30 m floor of the box
    demo = make_demo(random_rigid(rng), jittered_times(2.0, rng), tool)
    ep = demos.convert_episode(demo, T_BASE_TARGET, demos.ConversionConfig())
    assert ep.n_workspace_clamped == len(ep.t)
    assert np.all(ep.T_base_tool[:, 2, 3] >= demos.WORKSPACE_LOW[2])
    assert not ep.kept


def test_a_clean_episode_is_untouched_and_kept():
    rng = np.random.default_rng(10)
    demo = make_demo(random_rigid(rng), jittered_times(3.0, rng), gentle_tool)
    ep = demos.convert_episode(demo, T_BASE_TARGET, demos.ConversionConfig())
    assert ep.n_action_clipped == 0 and ep.n_workspace_clamped == 0
    assert ep.touched_fraction == 0.0 and ep.kept


def test_convert_drops_bad_episodes_and_concatenates_the_rest():
    rng = np.random.default_rng(11)
    good = make_demo(random_rigid(rng), jittered_times(2.0, rng), gentle_tool, episode_id=4)
    low = lambda s: tf.make_T([0.4, -0.3, 0.1], DOWN)
    bad = make_demo(random_rigid(rng), jittered_times(1.0, rng), low, success=False, episode_id=7)
    good2 = make_demo(random_rigid(rng), jittered_times(1.0, rng), gentle_tool, episode_id=9)
    out = demos.convert([good, bad, good2], T_BASE_TARGET, demos.ConversionConfig())
    assert out["obs"].shape == (30, 29) and out["obs"].dtype == np.float32
    assert out["actions"].shape == (30, 7) and out["actions"].dtype == np.float32
    np.testing.assert_array_equal(out["episode_id"], [4] * 20 + [9] * 10)
    np.testing.assert_array_equal(out["step"], list(range(20)) + list(range(10)))
    np.testing.assert_array_equal(out["kept"], [True, False, True])
    np.testing.assert_array_equal(out["episode_success"], [True, False, True])
    s = out["stats"]
    assert s["episodes_in"] == 3 and s["episodes_kept"] == 2 and s["total_steps"] == 30
    assert s["frac_clamped"] == pytest.approx(10 / 40) and s["frac_clipped"] == 0.0



def test_observations_decode_to_the_resampled_poses():
    rng = np.random.default_rng(12)
    panel = lambda s: gentle_tool(s) @ tf.make_T([0.0, 0.0, 0.005], tf.rot_x(np.pi))
    demo = make_demo(random_rigid(rng), jittered_times(2.0, rng), gentle_tool, panel_fn=panel)
    ep = demos.convert_episode(demo, T_BASE_TARGET, demos.ConversionConfig())
    assert ep.obs.shape == (20, 29) and ep.obs.dtype == np.float32
    for k in range(len(ep.t)):
        d = decode_obs(ep.obs[k])
        np.testing.assert_allclose(d["T_base_tool"], ep.T_base_tool[k], atol=1e-5)
        T_tool_panel = tf.inv_T(ep.T_base_tool[k]) @ ep.T_base_panel[k]
        np.testing.assert_allclose(d["T_tool_panel"], T_tool_panel, atol=1e-5)
        T_panel_target = tf.inv_T(ep.T_base_panel[k]) @ T_BASE_TARGET
        np.testing.assert_allclose(d["T_panel_target"], T_panel_target, atol=1e-5)



def valid_demo():
    rng = np.random.default_rng(13)
    return make_demo(random_rigid(rng), jittered_times(0.5, rng), gentle_tool)


def test_a_valid_demo_passes_validation():
    demos.validate_raw(valid_demo())


def _bad_rotation():
    d = valid_demo()
    T = d.T_world_tool.copy()
    T[3, :3, :3] *= 1.01
    return replace(d, T_world_tool=T)


def _non_increasing_time():
    d = valid_demo()
    t = d.t.copy()
    t[5] = t[4]
    return replace(d, t=t)


def _negative_width():
    d = valid_demo()
    w = d.gripper_width.copy()
    w[2] = -0.001
    return replace(d, gripper_width=w)


@pytest.mark.parametrize(
    "make_bad",
    [
        lambda: replace(valid_demo(), t=valid_demo().t[:-1]),
        lambda: replace(valid_demo(), T_world_panel=valid_demo().T_world_panel[:, :3, :]),
        lambda: replace(valid_demo(), gripper_width=valid_demo().gripper_width[:, None]),
        lambda: replace(valid_demo(), T_world_target=np.eye(3)),
        _non_increasing_time,
        _bad_rotation,
        _negative_width,
        lambda: replace(valid_demo(), t=valid_demo().t[:1], T_world_tool=valid_demo().T_world_tool[:1],
                        gripper_width=valid_demo().gripper_width[:1], T_world_panel=valid_demo().T_world_panel[:1]),
    ],
    ids=["t_length", "panel_shape", "width_shape", "target_shape", "time_order", "rotation", "width_sign", "one_sample"],
)
def test_validation_rejects_malformed_demos(make_bad):
    with pytest.raises(ValueError):
        demos.validate_raw(make_bad())



def test_save_and_load_round_trip_without_pickle(tmp_path):
    rng = np.random.default_rng(14)
    ds = [
        make_demo(random_rigid(rng), jittered_times(0.6, rng), gentle_tool, success=True, episode_id=3),
        make_demo(random_rigid(rng), jittered_times(1.0, rng), gentle_tool, success=False, episode_id=8),
    ]
    meta = {"source": "scripted", "seeds": [3, 8]}
    path = tmp_path / "raw.npz"
    demos.save_raw(ds, path, meta=meta)
    with np.load(path, allow_pickle=False) as z:
        assert list(z["episode_start"]) == [0, 31, 82]
    loaded, loaded_meta = demos.load_raw(path)
    assert loaded_meta == meta
    assert len(loaded) == 2
    for a, b in zip(ds, loaded):
        for name in ("t", "T_world_tool", "gripper_width", "T_world_panel", "T_world_target"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        assert a.success == b.success and a.episode_id == b.episode_id



def sim_trace(duration=4.0, hz=10.0):
    """A 10 Hz rollout-shaped trace: reach down, grasp at 1.5 s, lift and turn with the panel."""
    t = np.arange(int(round(duration * hz)) + 1) / hz
    T_base_tool, T_base_panel = [], []
    T_rest = tf.make_T([0.35, -0.45, 0.405], tf.rot_z(0.2))
    T_tool_panel = tf.make_T([0.0, 0.0, 0.005], tf.rot_x(np.pi))
    for s in t:
        down = min(s, 1.5)
        up = max(s - 1.5, 0.0)
        p = np.array([0.35 + 0.03 * up, -0.45 + 0.04 * up, 0.55 - 0.096 * down + 0.12 * up])
        R = (T_rest[:3, :3] @ tf.rot_x(np.pi)) @ tf.rotvec_to_mat([0.0, 0.25 * up, 0.0])
        T = tf.make_T(p, R)
        T_base_tool.append(T)
        T_base_panel.append(T @ T_tool_panel if s >= 1.5 else T_rest)
    return {
        "t": t,
        "T_base_tool": np.stack(T_base_tool),
        "T_base_panel": np.stack(T_base_panel),
        "attached": t >= 1.5,
        # Command in force at each sample: the step ending at 1.5 s (step 14) had suction on.
        "suction_cmd": t >= 1.5,
    }


def test_synthesis_without_noise_recovers_the_trace_exactly():
    trace = sim_trace()
    quiet = demos.SynthesisConfig(pos_noise=0.0, rot_noise=0.0, time_jitter=0.0, drop_frame_prob=0.0, width_noise=0.0)
    raw = demos.synthesize_raw(trace, T_BASE_TARGET, True, 5, np.random.default_rng(15), quiet)
    demos.validate_raw(raw)
    assert raw.episode_id == 5 and raw.success
    assert not np.allclose(raw.T_world_tool[0], trace["T_base_tool"][0], atol=0.1)  # expressed in a frame other than the base
    ep = demos.convert_episode(raw, T_BASE_TARGET, demos.ConversionConfig())
    assert len(ep.t) == len(trace["t"]) - 1
    np.testing.assert_allclose(ep.T_base_tool, trace["T_base_tool"], atol=1e-6)
    np.testing.assert_allclose(ep.T_base_panel, trace["T_base_panel"], atol=1e-6)
    np.testing.assert_array_equal(ep.obs[:, 28] > 0.5, trace["attached"][:-1])


def test_synthesis_with_noise_recovers_the_trace_within_a_few_millimetres():
    trace = sim_trace()
    for seed in range(5):
        rng = np.random.default_rng(100 + seed)
        raw = demos.synthesize_raw(trace, T_BASE_TARGET, True, seed, rng, demos.SynthesisConfig())
        demos.validate_raw(raw)
        dt = np.diff(raw.t)
        assert dt.min() > 0 and dt.max() > 0.03  # jittered 50 Hz with a few dropped frames
        assert np.any((raw.gripper_width > 0.005) & (raw.gripper_width < 0.075))  # partway widths, so the hand ramps
        ep = demos.convert_episode(raw, T_BASE_TARGET, demos.ConversionConfig())
        truth = demos.resample_poses(trace["t"], trace["T_base_tool"], np.append(ep.t, ep.t[-1] + 0.1))
        pos_err = np.linalg.norm(ep.T_base_tool[:, :3, 3] - truth[:, :3, 3], axis=1)
        rot_err = [tf.rot_angle(a[:3, :3], b[:3, :3]) for a, b in zip(ep.T_base_tool, truth)]
        assert pos_err.max() < 0.003, (seed, pos_err.max())
        assert max(rot_err) < 0.01, (seed, max(rot_err))
        np.testing.assert_array_equal(ep.obs[:, 28] > 0.5, trace["attached"][:-1])



def test_width_ramp_starts_at_the_command_switch_and_matches_the_hand_check():
    """Ramp 0.15 s, open 0.08 m, threshold 0.04 m, command on for steps 10 to 19 (samples in (1.0, 2.0])."""
    cfg = demos.SynthesisConfig(width_ramp_s=0.15, open_width=0.08)
    t_sim = np.arange(151) / 50.0
    cmd = (t_sim > 1.0 + 1e-9) & (t_sim <= 2.0 + 1e-9)
    width = demos._width_signal(t_sim, cmd, np.array([1.0, 1.1, 1.15, 2.0, 2.1, 2.15]), cfg)
    np.testing.assert_allclose(width, [0.08, 0.08 / 3, 0.0, 0.0, 0.16 / 3, 0.08], atol=1e-9)
    assert width[1] < 0.04 < width[4]  # closed one control step after closing starts, open one step after opening


def test_converted_suction_label_equals_the_command_on_every_step():
    """A clean 10 Hz episode with suction on for steps 14 to 24: labels copy the command, the flag lags it by one."""
    trace = sim_trace()
    m = len(trace["t"]) - 1
    step_cmd = (np.arange(m) >= 14) & (np.arange(m) < 25)
    trace["suction_cmd"] = np.r_[False, step_cmd]  # sample i closes step i - 1
    quiet = demos.SynthesisConfig(pos_noise=0.0, rot_noise=0.0, time_jitter=0.0, drop_frame_prob=0.0, width_noise=0.0)
    raw = demos.synthesize_raw(trace, T_BASE_TARGET, True, 0, np.random.default_rng(3), quiet)
    ep = demos.convert_episode(raw, T_BASE_TARGET, demos.ConversionConfig())
    np.testing.assert_array_equal(ep.actions[:, 6] > 0, step_cmd)
    np.testing.assert_array_equal(ep.obs[:, 28] > 0.5, np.r_[False, step_cmd[:-1]])


def test_synthesis_needs_the_suction_command():
    trace = sim_trace()
    del trace["suction_cmd"]
    with pytest.raises(KeyError):
        demos.synthesize_raw(trace, T_BASE_TARGET, True, 0, np.random.default_rng(0))
