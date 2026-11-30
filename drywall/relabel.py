"""Rewards recomputed from observations, so data without rewards can join an offline RL dataset.

Converted handheld demonstrations carry observations and actions but no
reward. The environment's reward is

    5 * (phi_next - phi) + 10 * success - 5 * drop - time_cost
      - 0.01 * mean(a[0:6]^2) - force_penalty - 0.5 * collision

and everything in it except the last two terms can be worked out from the
29-number observation, the action and the episode's ending. The progress phi
uses the distance from the tool to the panel's front face before the grasp and
the panel's position and angle error to the target while it is held, and the
observation holds both. The force penalty needs the wall contact force and the
collision penalty needs contacts between arm, panel and the cell, and a
handheld recording measures neither. Both are taken as zero here. On a
simulated episode with no collision and no force violation and with
observation noise off, the result matches the simulator's reward step by step.
With observation noise on, the progress term is computed from the noisy panel
estimate and so differs slightly.

This module uses only numpy and the pose helpers, like ``demos.py``.
"""

from __future__ import annotations

import numpy as np

from . import transforms as tf
from .obs import decode_obs

PANEL_HALF_THICKNESS = 0.005  # metres, the same value as env.HALF_T (a test checks it)


def progress_from_obs(obs) -> float:
    """The environment's progress phi for a state that has not ended yet, read from the observation."""
    o = decode_obs(obs)
    if o["attached"] > 0.5:
        T_pt = o["T_panel_target"]
        pos_err = float(np.linalg.norm(T_pt[:3, 3]))
        rot_err = tf.rot_angle(np.eye(3), T_pt[:3, :3])
        closeness = 0.6 * (1 - np.clip(pos_err / 1.0, 0, 1)) + 0.4 * (1 - np.clip(rot_err / np.pi, 0, 1))
        return 0.25 + 0.75 * float(closeness)
    # Before the grasp: distance from the tool to the centre of the panel's front face, in the tool frame.
    T_tp = o["T_tool_panel"]
    face_centre = T_tp[:3, 3] + PANEL_HALF_THICKNESS * T_tp[:3, 2]
    d_grasp = float(np.linalg.norm(face_centre))
    return 0.25 * (1 - float(np.clip(d_grasp / 0.5, 0, 1)))


def reward_from_obs(obs, action, next_obs, terminated, success, env_cfg) -> float:
    """Reward for one step without the force and collision penalties, which are taken as zero.

    ``success`` means this step placed the panel. It only counts when
    ``terminated`` is true, and a terminated step without success is a drop.
    """
    terminated = bool(terminated)
    placed = terminated and bool(success)
    dropped = terminated and not placed
    phi = progress_from_obs(obs)
    if placed:
        phi_next = 1.0
    elif dropped:
        phi_next = 0.0
    else:
        phi_next = progress_from_obs(next_obs)
    a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
    return (
        5.0 * (phi_next - phi)
        + 10.0 * placed
        - 5.0 * dropped
        - env_cfg.time_cost
        - 0.01 * float(np.mean(a[0:6] ** 2))
    )


def relabel_episode(obs, actions, next_obs, terminated, success, env_cfg) -> np.ndarray:
    """``reward_from_obs`` on every step. ``success`` is per step, true only where the panel was placed."""
    success = np.broadcast_to(np.asarray(success, dtype=bool), (len(obs),))
    return np.array(
        [reward_from_obs(o, a, o2, d, s, env_cfg) for o, a, o2, d, s in zip(obs, actions, next_obs, terminated, success)],
        dtype=np.float32,
    )
