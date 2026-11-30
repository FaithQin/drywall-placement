"""Shared test helpers: a tiny hand-driven way to move the tool through the env API."""

import numpy as np
import pytest

from drywall import controller as ctl
from drywall import transforms as tf
from drywall.env import DrywallEnv, EnvConfig


def drive(env: DrywallEnv, T_goal: np.ndarray, suction: bool, steps: int = 40, tol: float = 2e-3):
    """Step the env toward a tool pose with clipped deltas. Returns the last step tuple."""
    out = None
    for _ in range(steps):
        dpos, drot = ctl.delta_between(env.tool_pose(), T_goal)
        action = np.zeros(7)
        action[:3] = np.clip(dpos / env.cfg.max_dpos, -1, 1)
        action[3:6] = np.clip(drot / env.cfg.max_drot, -1, 1)
        action[6] = 1.0 if suction else -1.0
        out = env.step(action)
        if out[2] or out[3]:
            break
        if np.linalg.norm(dpos) < tol and np.linalg.norm(drot) < 5e-3:
            break
    return out


def grasp_pose(env: DrywallEnv, standoff: float = 0.0) -> np.ndarray:
    """Tool pose that seats the pad on the centre of the panel's front face."""
    half_thickness = 0.005
    return env.panel_pose() @ tf.make_T([0.0, 0.0, half_thickness + standoff], tf.rot_x(np.pi))


def pick_up(env: DrywallEnv, lift: float = 0.30):
    drive(env, grasp_pose(env, standoff=0.08), suction=False)
    drive(env, grasp_pose(env, standoff=0.0), suction=True, steps=15)
    T_up = env.tool_pose().copy()
    T_up[2, 3] += lift
    return drive(env, T_up, suction=True)


def tool_goal_for_panel(env: DrywallEnv, T_panel_goal: np.ndarray) -> np.ndarray:
    """Tool pose that puts the held panel at ``T_panel_goal``."""
    T_tool_panel = tf.inv_T(env.tool_pose()) @ env.panel_pose()
    return T_panel_goal @ tf.inv_T(T_tool_panel)


@pytest.fixture()
def env():
    e = DrywallEnv(EnvConfig())
    e.reset(seed=0)
    yield e
    e.close()
