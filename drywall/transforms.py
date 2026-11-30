"""Small pose-math helpers.

Conventions used everywhere in this repo:

* A pose is a 4x4 homogeneous matrix ``T_a_b``: the pose of frame ``b``
  expressed in frame ``a``. Chaining reads left to right,
  ``T_a_c = T_a_b @ T_b_c``.
* Small rotations (action deltas) are rotation vectors: axis times angle.
* Absolute orientations fed to a network use the 6D representation
  (the first two columns of the rotation matrix), which has no jumps.
* Quaternions follow MuJoCo and are ordered ``(w, x, y, z)``.
"""

from __future__ import annotations

import numpy as np


def skew(v) -> np.ndarray:
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rotvec_to_mat(rotvec) -> np.ndarray:
    """Rodrigues' formula: rotation vector to rotation matrix."""
    rotvec = np.asarray(rotvec, dtype=float)
    angle = np.linalg.norm(rotvec)
    K = skew(rotvec)
    if angle < 1e-8:
        return np.eye(3) + K
    return np.eye(3) + (np.sin(angle) / angle) * K + ((1.0 - np.cos(angle)) / angle**2) * (K @ K)


def mat_to_rotvec(R) -> np.ndarray:
    """Rotation matrix to rotation vector, with the angle in [0, pi]."""
    R = np.asarray(R, dtype=float)
    vee = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    sin_angle = 0.5 * np.linalg.norm(vee)
    cos_angle = 0.5 * (np.trace(R) - 1.0)
    angle = np.arctan2(sin_angle, cos_angle)
    if sin_angle > 1e-6:
        return vee / (2.0 * sin_angle) * angle
    if cos_angle > 0.0:
        return 0.5 * vee
    # Angle is pi (to within 1e-6): the axis is in the symmetric part of R.
    A = 0.5 * (R + np.eye(3))
    k = int(np.argmax(np.diag(A)))
    axis = A[:, k] / np.sqrt(A[k, k])
    return axis / np.linalg.norm(axis) * angle


def mat_to_rot6d(R) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    return np.concatenate([R[:, 0], R[:, 1]])


def rot6d_to_mat(d6) -> np.ndarray:
    """Gram-Schmidt on two 3-vectors, so any 6 numbers map to a valid rotation."""
    d6 = np.asarray(d6, dtype=float)
    a, b = d6[:3], d6[3:]
    x = a / np.linalg.norm(a)
    b = b - np.dot(x, b) * x
    y = b / np.linalg.norm(b)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def make_T(p, R) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def inv_T(T) -> np.ndarray:
    R, p = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ p
    return out


def rot_angle(Ra, Rb) -> float:
    """Size of the rotation that takes frame a onto frame b, in radians."""
    return float(np.linalg.norm(mat_to_rotvec(np.asarray(Ra).T @ np.asarray(Rb))))


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_quat(R) -> np.ndarray:
    rotvec = mat_to_rotvec(R)
    angle = np.linalg.norm(rotvec)
    if angle < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = rotvec / angle
    return np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])


def rot_x(angle: float) -> np.ndarray:
    return rotvec_to_mat([angle, 0.0, 0.0])


def rot_y(angle: float) -> np.ndarray:
    return rotvec_to_mat([0.0, angle, 0.0])


def rot_z(angle: float) -> np.ndarray:
    return rotvec_to_mat([0.0, 0.0, angle])
