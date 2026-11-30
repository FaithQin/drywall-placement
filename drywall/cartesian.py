"""Pure pose helpers for tool-frame deltas and the workspace box.

They depend only on numpy and the transforms module, so code that never runs
the simulator (demonstration conversion, for one) can share them with the
Cartesian controller without importing MuJoCo.
"""

from __future__ import annotations

import numpy as np

from . import transforms as tf

# Box the tool target is kept inside (robot base frame, metres). It keeps
# commanded poses reachable and away from the floor and the back of the cell.
WORKSPACE_LOW = np.array([0.10, -0.85, 0.30])
WORKSPACE_HIGH = np.array([0.76, 0.55, 1.30])


def apply_delta(T_tool: np.ndarray, dpos_tool, drot_tool) -> np.ndarray:
    """Pose reached by moving ``dpos_tool`` and turning ``drot_tool`` in the tool's own frame."""
    return T_tool @ tf.make_T(np.asarray(dpos_tool, dtype=float), tf.rotvec_to_mat(drot_tool))


def delta_between(T_tool: np.ndarray, T_goal: np.ndarray):
    """Tool-frame translation and rotation vector that take ``T_tool`` to ``T_goal``."""
    rel = tf.inv_T(T_tool) @ T_goal
    return rel[:3, 3].copy(), tf.mat_to_rotvec(rel[:3, :3])


def clip_norm(v, limit: float) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v if n <= limit else v * (limit / n)


def clamp_to_workspace(T: np.ndarray) -> np.ndarray:
    out = T.copy()
    out[:3, 3] = np.clip(T[:3, 3], WORKSPACE_LOW, WORKSPACE_HIGH)
    return out
