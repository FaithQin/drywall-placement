"""The 29 number policy observation: layout, encoding and decoding."""

import numpy as np
import pytest

from drywall import transforms as tf
from drywall.obs import OBS_DIM, OBS_LAYOUT, decode_obs, encode_obs


def poses():
    T_base_tool = tf.make_T([0.4, -0.3, 0.6], tf.rotvec_to_mat([3.0, 0.2, -0.1]))
    T_base_panel = tf.make_T([0.3, -0.5, 0.405], tf.rot_z(-1.3))
    T_base_target = tf.make_T([0.745, 0.05, 0.9], tf.rotvec_to_mat([1.2, -1.2, 1.2]))
    return T_base_tool, T_base_panel, T_base_target


def test_layout_slices_are_contiguous_and_cover_the_vector():
    assert OBS_DIM == 29
    cursor = 0
    for item in OBS_LAYOUT:
        assert item.start == cursor
        cursor += item.size
        assert item.deploy_source
    assert cursor == OBS_DIM
    assert [item.name for item in OBS_LAYOUT] == [
        "tool_pos_base",
        "tool_rot6d_base",
        "panel_pos_tool",
        "panel_rot6d_tool",
        "target_pos_panel",
        "target_rot6d_panel",
        "suction_cmd",
        "attached",
    ]


def test_encode_then_decode_recovers_every_pose():
    T_base_tool, T_base_panel, T_base_target = poses()
    obs = encode_obs(T_base_tool, T_base_panel, T_base_target, suction_cmd=True, attached=False)
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    dec = decode_obs(obs)
    np.testing.assert_allclose(dec["T_base_tool"], T_base_tool, atol=1e-6)
    np.testing.assert_allclose(dec["T_base_tool"] @ dec["T_tool_panel"], T_base_panel, atol=1e-6)
    np.testing.assert_allclose(
        dec["T_base_tool"] @ dec["T_tool_panel"] @ dec["T_panel_target"], T_base_target, atol=1e-6
    )
    assert dec["suction_cmd"] == 1.0 and dec["attached"] == 0.0


def test_relative_slices_hold_what_their_names_say():
    T_base_tool, T_base_panel, T_base_target = poses()
    obs = encode_obs(T_base_tool, T_base_panel, T_base_target, suction_cmd=False, attached=True)
    T_tool_panel = tf.inv_T(T_base_tool) @ T_base_panel
    T_panel_target = tf.inv_T(T_base_panel) @ T_base_target
    np.testing.assert_allclose(obs[0:3], T_base_tool[:3, 3], atol=1e-6)
    np.testing.assert_allclose(obs[9:12], T_tool_panel[:3, 3], atol=1e-6)
    np.testing.assert_allclose(obs[12:18], tf.mat_to_rot6d(T_tool_panel[:3, :3]), atol=1e-6)
    np.testing.assert_allclose(obs[18:21], T_panel_target[:3, 3], atol=1e-6)
    assert obs[27] == 0.0 and obs[28] == 1.0


def test_panel_on_target_reads_as_zero_placement_error():
    T_base_tool, _, T_base_target = poses()
    obs = encode_obs(T_base_tool, T_base_target, T_base_target, suction_cmd=True, attached=True)
    np.testing.assert_allclose(obs[18:21], 0.0, atol=1e-7)
    np.testing.assert_allclose(obs[21:27], [1, 0, 0, 0, 1, 0], atol=1e-7)


def test_relative_slices_do_not_change_when_the_whole_scene_is_moved():
    """Moving robot, panel and wall together changes only the base-frame tool pose."""
    T_base_tool, T_base_panel, T_base_target = poses()
    shift = tf.make_T([0.3, -0.2, 0.1], tf.rot_z(0.7))
    a = encode_obs(T_base_tool, T_base_panel, T_base_target, True, True)
    b = encode_obs(shift @ T_base_tool, shift @ T_base_panel, shift @ T_base_target, True, True)
    np.testing.assert_allclose(a[9:], b[9:], atol=1e-6)
    assert np.linalg.norm(a[:9] - b[:9]) > 0.1


def test_decode_rejects_a_vector_of_the_wrong_length():
    with pytest.raises(ValueError):
        decode_obs(np.zeros(28))
