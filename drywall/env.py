"""Gymnasium environment for the drywall placement task.

One step is one 10 Hz control period. The action is a small tool-frame pose
delta plus a suction command, the Cartesian controller turns it into joint
servo targets, and MuJoCo runs 50 physics substeps. Suction and the wall
fixture are weld constraints that the environment switches on and off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import gymnasium as gym
import mujoco
import numpy as np

from . import controller as ctl
from . import obs as obs_lib
from . import scene
from . import transforms as tf

HALF_T = float(scene.PANEL_HALF[2])  # half the panel thickness
PANEL_NOMINAL_YAW = -np.pi / 2       # panel long side along world -y on the rack


@dataclass
class EnvConfig:
    max_steps: int = 150
    max_dpos: float = 0.05              # metres per step at |a| = 1
    max_drot: float = 0.15              # radians per step at |a| = 1
    panel_xy_nominal: tuple = (0.28, -0.55)
    panel_xy_range: float = 0.06        # uniform +/- on each axis
    panel_yaw_range: float = 0.35       # uniform +/- around the nominal yaw
    target_yz_nominal: tuple = (0.0, 0.85)
    target_yz_range: tuple = (0.08, 0.06)
    panel_mass_range: tuple = (2.0, 2.0)
    arm_joint_noise: float = 0.03       # uniform +/- on each joint at reset
    obs_noise_pos: float = 0.0          # std of the panel position estimate
    obs_noise_rot: float = 0.0          # std of the panel orientation estimate
    pos_tol: float = 0.020
    rot_tol: float = math.radians(5)
    flush_tol: float = 0.005
    attach_gap: float = 0.008
    attach_tilt: float = 0.15
    force_limit: float = 300.0          # newtons: scripted placements peak at 42 to 81 (median), ramming near 800
    time_cost: float = 0.02
    trace_hz: float = 0.0               # pose samples per second for demo synthesis
    payload_comp_mass: float = 2.0      # controller's payload setting in kg, 0 disables it


class DrywallEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": scene.CONTROL_HZ}

    def __init__(self, cfg: Optional[EnvConfig] = None, render_size=(360, 640)):
        self.cfg = cfg or EnvConfig()
        self.model = scene.load_model()
        self.data = mujoco.MjData(self.model)
        self.controller = ctl.CartesianController(self.model)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_lib.OBS_DIM,), dtype=np.float32)

        m, ids = self.model, mujoco.mjtObj
        self._panel_body = scene.name2id(m, ids.mjOBJ_BODY, "panel")
        self._wrist_body = scene.name2id(m, ids.mjOBJ_BODY, "wrist3")
        self._panel_qadr = m.jnt_qposadr[scene.name2id(m, ids.mjOBJ_JOINT, "panel_free")]
        self._panel_dadr = m.jnt_dofadr[scene.name2id(m, ids.mjOBJ_JOINT, "panel_free")]
        self._target_mocap = m.body_mocapid[scene.name2id(m, ids.mjOBJ_BODY, "target")]
        self._suction_eq = scene.name2id(m, ids.mjOBJ_EQUALITY, "suction")
        self._fixture_eq = scene.name2id(m, ids.mjOBJ_EQUALITY, "fixture")
        self._nominal_mass = float(m.body_mass[self._panel_body])
        self._nominal_inertia = m.body_inertia[self._panel_body].copy()

        geom = lambda name: scene.name2id(m, ids.mjOBJ_GEOM, name)
        self._panel_geom, self._wall_geom, self._pad_geom = geom("panel_geom"), geom("wall"), geom(scene.PAD_GEOM)
        # Pairs of geoms that count as a collision when they touch: any arm link against a fixed part
        # of the cell or the panel, the suction pad against the rack, wall or floor, and the panel
        # against the floor or pedestal. Panel against wall is the intended contact and is not one.
        statics = {name: geom(name) for name in scene.STATIC_GEOMS}
        bad = set()
        for arm in scene.ARM_GEOMS:
            for other in (*statics.values(), self._panel_geom):
                bad.add(frozenset((geom(arm), other)))
        for other in ("rack", "wall", "floor"):
            bad.add(frozenset((self._pad_geom, statics[other])))
        for other in ("floor", "pedestal"):
            bad.add(frozenset((self._panel_geom, statics[other])))
        self._collision_pairs = bad
        self._wall_x = scene.geometry(m, self.data).wall_x

        self._render_size = render_size
        self._renderer: Optional[mujoco.Renderer] = None
        self._T_target = np.eye(4)
        self._contact_force = np.zeros(6)

    # True poses, read from the simulator state.

    def tool_pose(self) -> np.ndarray:
        return scene.site_pose(self.model, self.data, "tool")

    def panel_pose(self) -> np.ndarray:
        return scene.body_pose(self.model, self.data, "panel")

    def target_pose(self) -> np.ndarray:
        return self._T_target.copy()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        cfg, rng, m, d = self.cfg, self.np_random, self.model, self.data
        scene.reset_to_home(m, d)
        self.controller.reset()

        # Panel pose on the rack.
        xy = np.asarray(cfg.panel_xy_nominal) + rng.uniform(-cfg.panel_xy_range, cfg.panel_xy_range, 2)
        yaw = PANEL_NOMINAL_YAW + rng.uniform(-cfg.panel_yaw_range, cfg.panel_yaw_range)
        d.qpos[self._panel_qadr:self._panel_qadr + 3] = [xy[0], xy[1], scene.geometry(m, d).rack_top_z + HALF_T]
        d.qpos[self._panel_qadr + 3:self._panel_qadr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]

        # Target on the wall, half a thickness off the wall face.
        yz = np.asarray(cfg.target_yz_nominal) + rng.uniform(-1, 1, 2) * np.asarray(cfg.target_yz_range)
        self._T_target = tf.make_T([self._wall_x - HALF_T, yz[0], yz[1]], scene.target_rotation())
        d.mocap_pos[self._target_mocap] = self._T_target[:3, 3]
        d.mocap_quat[self._target_mocap] = tf.mat_to_quat(self._T_target[:3, :3])

        # Panel mass, with the inertia scaled so the density stays uniform.
        mass = float(rng.uniform(*cfg.panel_mass_range))
        m.body_mass[self._panel_body] = mass
        m.body_inertia[self._panel_body] = self._nominal_inertia * (mass / self._nominal_mass)

        q = d.qpos[:6] + rng.uniform(-cfg.arm_joint_noise, cfg.arm_joint_noise, 6)
        d.qpos[:6] = q
        d.ctrl[:6] = q
        mujoco.mj_forward(m, d)

        self._steps = 0
        self._suction_cmd = False
        self._attached = False
        self._placed = False
        self._dropped = False
        self._substep_count = 0
        self._phi = self._progress()
        self._clear_step_stats()
        if cfg.trace_hz > 0:
            self._trace = {k: [] for k in ("t", "T_base_tool", "T_base_panel", "attached")}
            self._next_sample = 0.0
            self._maybe_sample()
        return self.observe(), self._info()

    def step(self, action):
        cfg = self.cfg
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self._clear_step_stats()
        if cfg.trace_hz > 0:
            self._trace = {k: [] for k in self._trace}
        self._suction_cmd = bool(a[6] > 0.0)

        # Release happens at the start of the step, before the arm moves.
        if self._attached and not self._suction_cmd:
            self._release()

        # The controller's payload setting follows the vacuum switch. It always uses the
        # nominal mass, so a lighter or heavier panel leaves a residual for feedback to fix.
        self.controller.payload_mass = cfg.payload_comp_mass if self._attached else 0.0
        T_cmd = ctl.apply_delta(self.tool_pose(), a[0:3] * cfg.max_dpos, a[3:6] * cfg.max_drot)
        self.controller.track(self.data, T_cmd, on_substep=self._on_substep)
        mujoco.mj_forward(self.model, self.data)  # poses and contacts for the state after the last substep

        episode_over = self._placed or self._dropped
        if self._suction_cmd and not self._attached and not episode_over and self._pad_is_seated():
            self._attach()

        self._steps += 1
        phi_next = self._progress()
        success, drop = self._placed, self._dropped
        force_penalty = np.clip((self._wall_force - cfg.force_limit) / cfg.force_limit, 0.0, 1.0)
        reward = (
            5.0 * (phi_next - self._phi)
            + 10.0 * success
            - 5.0 * drop
            - cfg.time_cost
            - 0.01 * float(np.mean(a[0:6] ** 2))
            - force_penalty
            - 0.5 * self._collision
        )
        self._phi = phi_next
        terminated = success or drop
        truncated = (not terminated) and self._steps >= cfg.max_steps
        return self.observe(), float(reward), terminated, truncated, self._info()

    def observe(self) -> np.ndarray:
        """Policy observation. Noise, if configured, touches only the panel pose estimate."""
        cfg = self.cfg
        T_panel = self.panel_pose()
        if cfg.obs_noise_pos > 0 or cfg.obs_noise_rot > 0:
            dp = self.np_random.normal(0.0, cfg.obs_noise_pos, 3)
            dr = self.np_random.normal(0.0, cfg.obs_noise_rot, 3)
            T_panel = T_panel @ tf.make_T(dp, tf.rotvec_to_mat(dr))
        return obs_lib.encode_obs(self.tool_pose(), T_panel, self._T_target, self._suction_cmd, self._attached)

    def physics_step(self) -> None:
        """One raw physics step with the servos holding their last command."""
        mujoco.mj_step(self.model, self.data)

    def render(self) -> np.ndarray:
        if self._renderer is None:
            h, w = self._render_size
            self._renderer = mujoco.Renderer(self.model, height=h, width=w)
            self._camera = mujoco.MjvCamera()
            self._camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            self._camera.lookat[:] = [0.42, -0.22, 0.72]
            self._camera.distance = 2.5
            self._camera.azimuth = 50.0  # looking from the robot's right rear toward the wall
            self._camera.elevation = -24.0
        self._renderer.update_scene(self.data, camera=self._camera)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _pad_is_seated(self) -> bool:
        """Pad face close to the panel's front face, inside its outline, and nearly parallel."""
        cfg = self.cfg
        T_panel_tool = tf.inv_T(self.panel_pose()) @ self.tool_pose()
        x, y, z = T_panel_tool[:3, 3]
        gap = z - HALF_T
        tilt = math.acos(np.clip(-T_panel_tool[2, 2], -1.0, 1.0))  # tool z should point along -panel z
        inside = abs(x) <= scene.PANEL_HALF[0] and abs(y) <= scene.PANEL_HALF[1]
        return abs(gap) <= cfg.attach_gap and inside and tilt <= cfg.attach_tilt

    def _weld_here(self, eq_id: int, body1: int) -> None:
        """Switch a weld on at the current relative pose of body1 and the panel, so nothing jumps."""
        d = self.data
        T1 = tf.make_T(d.xpos[body1], d.xmat[body1].reshape(3, 3))
        T_rel = tf.inv_T(T1) @ self.panel_pose()
        self.model.eq_data[eq_id, 0:3] = 0.0  # anchor at the panel origin
        self.model.eq_data[eq_id, 3:6] = T_rel[:3, 3]
        self.model.eq_data[eq_id, 6:10] = tf.mat_to_quat(T_rel[:3, :3])
        self.model.eq_data[eq_id, 10] = 1.0
        d.eq_active[eq_id] = 1

    def _attach(self) -> None:
        self._weld_here(self._suction_eq, self._wrist_body)
        self._attached = True

    def _release(self) -> None:
        self.data.eq_active[self._suction_eq] = 0
        self._attached = False
        pos_err, rot_err, flush_err = self._placement_errors()
        cfg = self.cfg
        if pos_err <= cfg.pos_tol and rot_err <= cfg.rot_tol and flush_err <= cfg.flush_tol:
            self._weld_here(self._fixture_eq, 0)  # body 0 is the world
            self._placed = True
        else:
            self._dropped = True

    def _placement_errors(self):
        T_panel = self.panel_pose()
        pos_err = float(np.linalg.norm(T_panel[:3, 3] - self._T_target[:3, 3]))
        rot_err = tf.rot_angle(T_panel[:3, :3], self._T_target[:3, :3])
        flush_err = abs(self._wall_x - HALF_T - T_panel[0, 3])  # back face to wall face
        return pos_err, rot_err, flush_err

    def _progress(self) -> float:
        if self._placed:
            return 1.0
        if self._dropped:
            return 0.0
        if self._attached:
            pos_err, rot_err, _ = self._placement_errors()
            closeness = 0.6 * (1 - np.clip(pos_err / 1.0, 0, 1)) + 0.4 * (1 - np.clip(rot_err / np.pi, 0, 1))
            return 0.25 + 0.75 * float(closeness)
        T_panel = self.panel_pose()
        face_centre = T_panel[:3, 3] + HALF_T * T_panel[:3, 2]
        d_grasp = np.linalg.norm(self.tool_pose()[:3, 3] - face_centre)
        return 0.25 * (1 - float(np.clip(d_grasp / 0.5, 0, 1)))

    def _clear_step_stats(self) -> None:
        self._wall_force = 0.0
        self._wall_contact = False
        self._collision = False

    def _on_substep(self, d: mujoco.MjData) -> None:
        """Called after every physics substep: wall force, collisions and trace samples."""
        self._substep_count += 1
        wall_force = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            pair = frozenset((c.geom1, c.geom2))
            if pair == {self._panel_geom, self._wall_geom}:
                mujoco.mj_contactForce(self.model, d, i, self._contact_force)
                wall_force += self._contact_force[0]  # normal component in the contact frame
                self._wall_contact = True
            elif pair in self._collision_pairs:
                self._collision = True
        self._wall_force = max(self._wall_force, wall_force)
        if self.cfg.trace_hz > 0:
            self._maybe_sample()

    def _maybe_sample(self) -> None:
        t = self._substep_count * self.model.opt.timestep
        if t + 1e-9 < self._next_sample:
            return
        mujoco.mj_kinematics(self.model, self.data)  # poses for the state after this substep
        self._trace["t"].append(t)
        self._trace["T_base_tool"].append(self.tool_pose())
        self._trace["T_base_panel"].append(self.panel_pose())
        self._trace["attached"].append(self._attached)
        self._next_sample += 1.0 / self.cfg.trace_hz

    def _info(self) -> dict:
        d = self.data
        pos_err, rot_err, _ = self._placement_errors()
        info = {
            "success": self._placed,
            "dropped": self._dropped,
            "attached": self._attached,
            "placed": self._placed,
            "pos_err": pos_err,
            "rot_err": rot_err,
            "wall_force": self._wall_force,
            "wall_contact": self._wall_contact,
            "collision": self._collision,
            "force_violation": self._wall_force > self.cfg.force_limit,
            "privileged": {
                "panel_velocity": d.qvel[self._panel_dadr:self._panel_dadr + 6].copy(),
                "wall_force": self._wall_force,
                "panel_mass": float(self.model.body_mass[self._panel_body]),
                "joint_pos": d.qpos[:6].copy(),
                "joint_vel": d.qvel[:6].copy(),
                "T_base_tool": self.tool_pose(),
                "T_base_panel": self.panel_pose(),
                "T_base_target": self.target_pose(),
            },
        }
        if self.cfg.trace_hz > 0:
            info["trace"] = {
                "t": np.array(self._trace["t"]),
                "T_base_tool": np.array(self._trace["T_base_tool"]).reshape(-1, 4, 4),
                "T_base_panel": np.array(self._trace["T_base_panel"]).reshape(-1, 4, 4),
                "attached": np.array(self._trace["attached"], dtype=bool),
            }
        return info
