"""Scripted demonstrator for the placement task.

The policy is memoryless. Every action is computed from the current
29-number observation, the two configs, a few facts about the cell that an
installer would know (rack height, a safe carrying height), and values drawn
once per episode in ``reset``, so a feed-forward network can imitate it
exactly.

The phase is read off the observation each step:

1. Reach. Hover above the grasp point and descend along the panel normal as
   the lateral and tilt errors shrink (a funnel). Suction goes on near contact.
2. Lift. Attached, low and still flat: go straight up to the carrying height.
3. Transport. Head for a pre-place pose off the wall with the target
   orientation, standing further off the wall while the rotation error is large.
4. Press. The same funnel as the reach: close the gap to the wall only as the
   lateral and rotation errors shrink, slowing down as the gap closes.
5. Release. Suction off once the panel is inside a tight tolerance and flush.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import controller as ctl
from . import transforms as tf
from .env import HALF_T, DrywallEnv, EnvConfig
from .obs import decode_obs

RACK_TOP_Z = 0.40     # height of the rack the panels arrive on
CARRY_Z = RACK_TOP_Z + 0.30  # panel centre height that clears the rack even when vertical
HOVER = 0.10          # pad standoff above the grasp point while still far off
PRE_PLACE = 0.13      # panel standoff from the wall before pressing
APPROACH_MIN = 0.004  # closest the goal may move toward contact in one step, right at contact
# The funnel ends half a millimetre past the wall face, a light preload, so the arm
# keeps the panel in contact with the wall.
FINAL_OFFSET = -0.0005
RELEASE_FLUSH = 0.6   # release only within this fraction of the env's flush tolerance
RELEASE_GAP = 0.0     # and only once the panel reads at or past the wall face, in contact


def approach_step(gap: float) -> float:
    """How much closer to contact the goal may move in one step: half the gap, at least 4 mm.

    It limits only motion toward the contact, so the pad and the panel arrive slowly
    while sideways corrections keep their full step size.
    """
    return max(APPROACH_MIN, 0.5 * gap)


@dataclass
class ScriptedConfig:
    action_noise: float = 0.0          # Gaussian std on the six motion numbers
    grasp_offset_range: float = 0.03   # grasp point drawn uniformly within +/- this, panel frame
    release_pos_tol: float = 0.010
    release_rot_tol: float = math.radians(2.0)
    early_release_prob: float = 0.0    # per-step chance of letting go while carrying
    speed: float = 1.0                 # scale on the step cap (values above 1 are capped by the env)


class ScriptedPolicy:
    def __init__(self, cfg: ScriptedConfig, env_cfg: EnvConfig):
        self.cfg = cfg
        self.env_cfg = env_cfg
        self.reset(np.random.default_rng(0))

    def reset(self, rng: np.random.Generator) -> None:
        """Draw the per-episode grasp offset and keep the generator for per-step noise."""
        self._rng = rng
        r = self.cfg.grasp_offset_range
        self.grasp_offset = rng.uniform(-r, r, 2)

    def act(self, obs: np.ndarray) -> np.ndarray:
        o = decode_obs(obs)
        T_tool = o["T_base_tool"]
        T_panel = T_tool @ o["T_tool_panel"]
        T_target = T_panel @ o["T_panel_target"]
        if o["attached"] > 0.5:
            T_goal, suction = self._carry_goal(T_tool, T_panel, T_target, o["T_tool_panel"])
            if suction and self._rng.random() < self.cfg.early_release_prob:
                suction = False
        else:
            T_goal, suction = self._reach_goal(T_tool, T_panel)
        if T_goal is None:  # release: stay still and let go
            return np.array([0, 0, 0, 0, 0, 0, -1.0])
        return self._step_towards(T_tool, T_goal, suction)

    def _reach_goal(self, T_tool, T_panel):
        gx, gy = self.grasp_offset
        T_grasp = T_panel @ tf.make_T([gx, gy, HALF_T], tf.rot_x(np.pi))
        rel = tf.inv_T(T_grasp) @ T_tool
        lateral = np.linalg.norm(rel[:2, 3])
        tilt = tf.rot_angle(np.eye(3), rel[:3, :3])
        height = -rel[2, 3]  # tool z points into the panel, so "above" is negative z
        # Funnel: allowed standoff shrinks with the error, and goes slightly negative to seat the pad.
        standoff = float(np.clip(3.0 * lateral + 0.3 * tilt - 0.004, -0.002, HOVER))
        standoff = max(standoff, height - approach_step(height))
        suction = lateral < 0.01 and tilt < 0.1 and height < 0.015
        return T_grasp @ tf.make_T([0, 0, -standoff], np.eye(3)), suction

    def _carry_goal(self, T_tool, T_panel, T_target, T_tool_panel):
        to_tool = tf.inv_T(T_tool_panel)  # panel pose -> tool pose that holds it there
        tilt_from_flat = math.acos(np.clip(T_panel[2, 2], -1.0, 1.0))
        if T_panel[2, 3] < CARRY_Z and tilt_from_flat < 0.3:
            # Lift: straight up, orientation unchanged.
            T_up = T_panel.copy()
            T_up[2, 3] = CARRY_Z + 0.03
            return T_up @ to_tool, True

        rel = tf.inv_T(T_target) @ T_panel  # panel in the target frame, whose z points off the wall
        lateral = np.linalg.norm(rel[:2, 3])
        normal = rel[2, 3]
        rot = tf.rot_angle(np.eye(3), rel[:3, :3])
        if (
            np.linalg.norm(rel[:3, 3]) < self.cfg.release_pos_tol
            and rot < self.cfg.release_rot_tol
            and abs(normal) < RELEASE_FLUSH * self.env_cfg.flush_tol
            and normal < RELEASE_GAP
        ):
            return None, False
        # Transport and press share one funnel. Far off it is the pre-place pose,
        # pushed back while the panel is still turning. Close in, the standoff shrinks
        # with the lateral and rotation errors. The dead zones (6 mm, 1.5 degrees) sit
        # above the sag left when the panel is lighter or heavier than the controller's
        # payload setting, and above the observation noise. The funnel ends at
        # FINAL_OFFSET, just past the wall face, so the panel is pressed lightly.
        # The arm is stiff, so a deeper goal would raise the contact force quickly.
        far = PRE_PLACE + 0.10 * rot
        funnel = 2.5 * max(lateral - 0.006, 0.0) + 1.5 * max(rot - math.radians(1.5), 0.0) + FINAL_OFFSET
        standoff = max(min(far, funnel), normal - approach_step(normal))
        T_goal_panel = T_target @ tf.make_T([0, 0, standoff], np.eye(3))
        return T_goal_panel @ to_tool, True

    def _step_towards(self, T_tool, T_goal, suction: bool) -> np.ndarray:
        cfg, ecfg = self.cfg, self.env_cfg
        dpos, drot = ctl.delta_between(T_tool, T_goal)
        dpos = ctl.clip_norm(dpos, min(ecfg.max_dpos, cfg.speed * ecfg.max_dpos))
        drot = ctl.clip_norm(drot, min(ecfg.max_drot, cfg.speed * ecfg.max_drot))
        motion = np.concatenate([dpos / ecfg.max_dpos, drot / ecfg.max_drot])
        if cfg.action_noise > 0:
            motion = motion + self._rng.normal(0.0, cfg.action_noise, 6)
        return np.concatenate([np.clip(motion, -1.0, 1.0), [1.0 if suction else -1.0]])


def run_episode(env: DrywallEnv, policy: ScriptedPolicy, seed: int, frames: Optional[list] = None) -> dict:
    """Roll one episode and summarise it. Pass a list as ``frames`` to collect rendered images."""
    obs, info = env.reset(seed=seed)
    policy.reset(np.random.default_rng([seed, 1]))
    actions, steps = [], 0
    collision = force_violation = False
    if frames is not None:
        frames.append(env.render())
    while True:
        action = policy.act(obs)
        obs, _, terminated, truncated, info = env.step(action)
        actions.append(action)
        steps += 1
        collision |= info["collision"]
        force_violation |= info["force_violation"]
        if frames is not None:
            frames.append(env.render())
        if terminated or truncated:
            break
    return {
        "seed": seed,
        "success": info["success"],
        "dropped": info["dropped"],
        "steps": steps,
        "pos_err": info["pos_err"],
        "rot_err": info["rot_err"],
        "collision": collision,
        "force_violation": force_violation,
        "actions": np.array(actions),
    }
