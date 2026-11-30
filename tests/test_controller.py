"""The Cartesian layer: tool-frame deltas in, joint position targets out."""

import mujoco
import numpy as np
import pytest

from drywall import controller as ctl
from drywall import scene
from drywall import transforms as tf


@pytest.fixture()
def sim():
    model = scene.load_model()
    data = mujoco.MjData(model)
    scene.reset_to_home(model, data)
    return model, data, ctl.CartesianController(model)


def test_delta_is_applied_in_the_tool_frame():
    # Tool z points along world -z here, so "5 cm along tool z" is 5 cm down.
    T_tool = tf.make_T([0.4, -0.3, 0.6], tf.rot_x(np.pi))
    T_new = ctl.apply_delta(T_tool, [0.0, 0.0, 0.05], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(T_new[:3, 3], [0.4, -0.3, 0.55], atol=1e-12)
    np.testing.assert_allclose(T_new[:3, :3], T_tool[:3, :3], atol=1e-12)


def test_delta_between_is_the_inverse_of_apply_delta():
    T_tool = tf.make_T([0.4, -0.3, 0.6], tf.rotvec_to_mat([0.3, -2.9, 0.2]))
    dpos, drot = np.array([0.02, -0.03, 0.01]), np.array([0.05, -0.02, 0.1])
    got_pos, got_rot = ctl.delta_between(T_tool, ctl.apply_delta(T_tool, dpos, drot))
    np.testing.assert_allclose(got_pos, dpos, atol=1e-9)
    np.testing.assert_allclose(got_rot, drot, atol=1e-9)


def test_ik_reaches_a_nearby_pose(sim):
    model, data, controller = sim
    T_goal = ctl.apply_delta(scene.site_pose(model, data, "tool"), [0.04, -0.03, 0.02], [0.0, 0.05, 0.1])
    q = controller.solve(data.qpos[:6].copy(), T_goal)
    T_reached = controller.forward(q)
    assert np.linalg.norm(T_reached[:3, 3] - T_goal[:3, 3]) < 1e-3
    assert tf.rot_angle(T_reached[:3, :3], T_goal[:3, :3]) < 5e-3


def test_ik_respects_joint_limits(sim):
    model, data, controller = sim
    far = tf.make_T([2.0, 2.0, 2.0], np.eye(3))  # unreachable on purpose
    q = controller.solve(data.qpos[:6].copy(), far)
    assert np.all(q >= controller.q_low - 1e-9) and np.all(q <= controller.q_high + 1e-9)


def test_tracking_a_fixed_pose_converges(sim):
    model, data, controller = sim
    T_goal = ctl.apply_delta(scene.site_pose(model, data, "tool"), [0.05, 0.05, -0.05], [0.0, 0.0, 0.2])
    for _ in range(12):
        controller.track(data, T_goal)
    T_now = scene.site_pose(model, data, "tool")
    assert np.linalg.norm(T_now[:3, 3] - T_goal[:3, 3]) < 3e-3
    assert tf.rot_angle(T_now[:3, :3], T_goal[:3, :3]) < 1e-2


def test_one_control_step_moves_most_of_the_commanded_delta(sim):
    model, data, controller = sim
    T_start = scene.site_pose(model, data, "tool")
    controller.track(data, ctl.apply_delta(T_start, [0.0, 0.0, -0.04], [0.0, 0.0, 0.0]))
    moved_up = scene.site_pose(model, data, "tool")[2, 3] - T_start[2, 3]
    assert 0.02 < moved_up <= 0.041  # tool z points down, so -z in the tool frame is up


def test_arm_can_turn_the_tool_from_down_to_facing_the_wall(sim):
    """The 90 degree turn the task needs, taken in small clipped steps."""
    model, data, controller = sim
    T_goal = tf.make_T([0.60, 0.0, 0.85], scene.target_rotation() @ tf.rot_x(np.pi))
    for _ in range(60):
        T_now = scene.site_pose(model, data, "tool")
        dpos, drot = ctl.delta_between(T_now, T_goal)
        dpos, drot = ctl.clip_norm(dpos, 0.05), ctl.clip_norm(drot, 0.15)
        controller.track(data, ctl.apply_delta(T_now, dpos, drot))
    T_now = scene.site_pose(model, data, "tool")
    assert np.linalg.norm(T_now[:3, 3] - T_goal[:3, 3]) < 5e-3
    assert tf.rot_angle(T_now[:3, :3], T_goal[:3, :3]) < 2e-2
    np.testing.assert_allclose(T_now[:3, 2], [1.0, 0.0, 0.0], atol=0.03)  # facing the wall


def test_workspace_clamp_keeps_targets_inside_the_reachable_box():
    T = tf.make_T([5.0, -5.0, 0.0], np.eye(3))
    clamped = ctl.clamp_to_workspace(T)
    assert np.all(clamped[:3, 3] >= ctl.WORKSPACE_LOW) and np.all(clamped[:3, 3] <= ctl.WORKSPACE_HIGH)
    inside = tf.make_T([0.4, -0.3, 0.7], np.eye(3))
    np.testing.assert_allclose(ctl.clamp_to_workspace(inside), inside)
