"""Pose math checked against examples worked out by hand."""

import numpy as np
import pytest

from drywall import transforms as tf


def test_rotvec_quarter_turn_about_z_matches_hand_computed_matrix():
    R = tf.rotvec_to_mat(np.array([0.0, 0.0, np.pi / 2]))
    expected = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(R, expected, atol=1e-12)


def test_zero_rotvec_is_identity():
    np.testing.assert_allclose(tf.rotvec_to_mat(np.zeros(3)), np.eye(3), atol=1e-12)
    np.testing.assert_allclose(tf.mat_to_rotvec(np.eye(3)), np.zeros(3), atol=1e-12)


@pytest.mark.parametrize(
    "rotvec",
    [
        [0.3, -0.2, 0.1],
        [1e-9, 0.0, 0.0],
        [0.0, 1.2, 0.0],
        [2.0, 1.0, -1.5],
        [np.pi - 1e-4, 0.0, 0.0],
    ],
)
def test_rotvec_round_trip(rotvec):
    rotvec = np.asarray(rotvec, dtype=float)
    np.testing.assert_allclose(tf.mat_to_rotvec(tf.rotvec_to_mat(rotvec)), rotvec, atol=1e-6)


def test_rotation_matrices_are_orthonormal_with_unit_determinant():
    R = tf.rotvec_to_mat(np.array([0.7, -1.1, 0.4]))
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_rot6d_is_the_first_two_columns():
    R = tf.rotvec_to_mat(np.array([0.0, 0.0, np.pi / 2]))
    np.testing.assert_allclose(tf.mat_to_rot6d(R), [0.0, 1.0, 0.0, -1.0, 0.0, 0.0], atol=1e-12)


def test_rot6d_round_trip_and_repair_of_a_noisy_vector():
    R = tf.rotvec_to_mat(np.array([0.4, 0.9, -0.3]))
    np.testing.assert_allclose(tf.rot6d_to_mat(tf.mat_to_rot6d(R)), R, atol=1e-12)
    noisy = tf.mat_to_rot6d(R) * 1.7 + 0.01
    repaired = tf.rot6d_to_mat(noisy)
    np.testing.assert_allclose(repaired @ repaired.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(repaired) == pytest.approx(1.0)


def test_relative_pose_of_b_seen_from_a():
    # Frame a sits at x = 1 and is turned a quarter turn about z, so its x axis
    # points along world y. Frame b sits at (1, 2, 0). Seen from a, b is 2 m
    # straight ahead along a's x axis.
    T_a = tf.make_T([1.0, 0.0, 0.0], tf.rotvec_to_mat(np.array([0.0, 0.0, np.pi / 2])))
    T_b = tf.make_T([1.0, 2.0, 0.0], np.eye(3))
    rel = tf.inv_T(T_a) @ T_b
    np.testing.assert_allclose(rel[:3, 3], [2.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(tf.inv_T(T_a) @ T_a, np.eye(4), atol=1e-12)


def test_rot_angle_is_the_size_of_the_rotation_between_two_frames():
    Ra = tf.rotvec_to_mat(np.array([0.2, 0.1, -0.4]))
    Rb = Ra @ tf.rotvec_to_mat(np.array([0.0, 0.3, 0.0]))
    assert tf.rot_angle(Ra, Rb) == pytest.approx(0.3)
    assert tf.rot_angle(Ra, Ra) == pytest.approx(0.0, abs=1e-7)


def test_quaternion_conventions_match_mujoco_wxyz():
    np.testing.assert_allclose(tf.quat_to_mat([1.0, 0.0, 0.0, 0.0]), np.eye(3), atol=1e-12)
    half = np.sqrt(0.5)
    np.testing.assert_allclose(
        tf.quat_to_mat([half, 0.0, 0.0, half]),
        tf.rotvec_to_mat(np.array([0.0, 0.0, np.pi / 2])),
        atol=1e-12,
    )
    R = tf.rotvec_to_mat(np.array([0.5, -0.8, 1.1]))
    np.testing.assert_allclose(tf.quat_to_mat(tf.mat_to_quat(R)), R, atol=1e-9)
