"""The policy observation: one layout, used by the simulator and by demo conversion.

Every entry is something a physical robot cell could supply. Simulation-only
quantities (contact force, panel velocity, panel mass, exact joint state) are
kept out of this vector and returned separately by the environment.

The tool pose is given in the robot base frame. Everything else is relative:
the panel as seen from the tool, and the target as seen from the panel. The
last block is the placement error the policy has to drive to zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import transforms as tf


@dataclass(frozen=True)
class ObsItem:
    name: str
    start: int
    size: int
    deploy_source: str  # where this number comes from on a real robot

    @property
    def slice(self) -> slice:
        return slice(self.start, self.start + self.size)


def _layout(entries) -> tuple:
    items, cursor = [], 0
    for name, size, source in entries:
        items.append(ObsItem(name, cursor, size, source))
        cursor += size
    return tuple(items)


OBS_LAYOUT = _layout(
    [
        ("tool_pos_base", 3, "forward kinematics from joint encoders"),
        ("tool_rot6d_base", 6, "forward kinematics from joint encoders"),
        ("panel_pos_tool", 3, "panel pose estimate from the wrist or external RGB-D camera"),
        ("panel_rot6d_tool", 6, "panel pose estimate from the wrist or external RGB-D camera"),
        ("target_pos_panel", 3, "wall target from a fiducial or site survey, relative to the panel estimate"),
        ("target_rot6d_panel", 6, "wall target from a fiducial or site survey, relative to the panel estimate"),
        ("suction_cmd", 1, "last suction command held by the controller"),
        ("attached", 1, "vacuum pressure switch on the pad"),
    ]
)
OBS_DIM = sum(item.size for item in OBS_LAYOUT)
_SLICES = {item.name: item.slice for item in OBS_LAYOUT}


def encode_obs(
    T_base_tool: np.ndarray,
    T_base_panel: np.ndarray,
    T_base_target: np.ndarray,
    suction_cmd: bool,
    attached: bool,
) -> np.ndarray:
    T_tool_panel = tf.inv_T(T_base_tool) @ T_base_panel
    T_panel_target = tf.inv_T(T_base_panel) @ T_base_target
    return np.concatenate(
        [
            T_base_tool[:3, 3],
            tf.mat_to_rot6d(T_base_tool[:3, :3]),
            T_tool_panel[:3, 3],
            tf.mat_to_rot6d(T_tool_panel[:3, :3]),
            T_panel_target[:3, 3],
            tf.mat_to_rot6d(T_panel_target[:3, :3]),
            [float(suction_cmd), float(attached)],
        ]
    ).astype(np.float32)


def decode_obs(obs: np.ndarray) -> dict:
    """Turn an observation vector back into poses. Inverse of ``encode_obs``."""
    obs = np.asarray(obs, dtype=float)
    if obs.shape != (OBS_DIM,):
        raise ValueError(f"expected an observation of shape ({OBS_DIM},), got {obs.shape}")

    def pose(pos_name: str, rot_name: str) -> np.ndarray:
        return tf.make_T(obs[_SLICES[pos_name]], tf.rot6d_to_mat(obs[_SLICES[rot_name]]))

    return {
        "T_base_tool": pose("tool_pos_base", "tool_rot6d_base"),
        "T_tool_panel": pose("panel_pos_tool", "panel_rot6d_tool"),
        "T_panel_target": pose("target_pos_panel", "target_rot6d_panel"),
        "suction_cmd": float(obs[_SLICES["suction_cmd"]][0]),
        "attached": float(obs[_SLICES["attached"]][0]),
    }
