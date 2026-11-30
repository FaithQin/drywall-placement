"""Loading the MuJoCo scene and reading poses and geometry out of it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from . import transforms as tf

SCENE_XML = Path(__file__).parent / "assets" / "scene.xml"

ARM_JOINTS = ("j1", "j2", "j3", "j4", "j5", "j6")

CONTROL_HZ = 10
PHYSICS_HZ = 500
SUBSTEPS = PHYSICS_HZ // CONTROL_HZ

PANEL_HALF = np.array([0.3, 0.2, 0.005])

# Geoms that belong to the arm. The pad is listed separately because it is
# the one part of the arm that is meant to touch the panel.
ARM_GEOMS = (
    "base_geom",
    "shoulder_geom",
    "upper_arm_geom",
    "forearm_geom",
    "wrist1_geom",
    "wrist2_geom",
)
PAD_GEOM = "pad"
STATIC_GEOMS = ("floor", "pedestal", "rack", "wall")


def load_model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(SCENE_XML))


def name2id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    idx = mujoco.mj_name2id(model, kind, name)
    if idx < 0:
        raise KeyError(f"no {kind.name} named {name!r} in the scene")
    return idx


def reset_to_home(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    key = name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)


def site_pose(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
    sid = name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    return tf.make_T(data.site_xpos[sid], data.site_xmat[sid].reshape(3, 3))


def body_pose(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
    bid = name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    return tf.make_T(data.xpos[bid], data.xmat[bid].reshape(3, 3))


@dataclass(frozen=True)
class Geometry:
    wall_x: float            # x of the wall face that the panel goes against
    wall_normal: np.ndarray  # unit normal of that face, pointing at the robot
    rack_top_z: float


def geometry(model: mujoco.MjModel, data: mujoco.MjData) -> Geometry:
    wall = name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wall")
    rack = name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rack")
    return Geometry(
        wall_x=float(model.geom_pos[wall][0] - model.geom_size[wall][0]),
        wall_normal=np.array([-1.0, 0.0, 0.0]),
        rack_top_z=float(model.geom_pos[rack][2] + model.geom_size[rack][2]),
    )


def target_rotation() -> np.ndarray:
    """Orientation of a panel that sits flush on the wall, long side level.

    Panel x (long side) runs along world -y, panel y (short side) points up,
    and the panel's face normal points away from the wall toward the robot.
    """
    return np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
