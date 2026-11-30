"""Cartesian control layer.

The policy outputs small tool-frame pose deltas, and this module turns each
one into a Cartesian pose target, solves inverse kinematics for it and ramps
the joint position servos to the solution over one control period. A physical
arm splits the work the same way, with the learned policy on top, a Cartesian
pose interface in the middle and joint servos at the bottom.
"""

from __future__ import annotations

from typing import Callable, Optional

import mujoco
import numpy as np

from . import scene
from . import transforms as tf

# The pure pose helpers live in cartesian.py so code without the simulator can share
# them. They are re-exported here, so ``controller.apply_delta`` and the other helpers still work.
from .cartesian import (  # noqa: F401
    WORKSPACE_HIGH,
    WORKSPACE_LOW,
    apply_delta,
    clamp_to_workspace,
    clip_norm,
    delta_between,
)


class CartesianController:
    """Damped least-squares IK plus a joint-space ramp, with a payload setting."""

    def __init__(
        self,
        model: mujoco.MjModel,
        damping: float = 0.03,
        max_iters: int = 40,
        max_joint_step: float = 0.5,
    ):
        self.model = model
        self.damping = damping
        self.max_iters = max_iters
        self.max_joint_step = max_joint_step
        self._ik_data = mujoco.MjData(model)  # scratch copy, never stepped
        self._site = scene.name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tool")
        joint_ids = [scene.name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in scene.ARM_JOINTS]
        self._qadr = np.array([model.jnt_qposadr[j] for j in joint_ids])
        self._dadr = np.array([model.jnt_dofadr[j] for j in joint_ids])
        self.q_low = np.array([model.jnt_range[j][0] for j in joint_ids])
        self.q_high = np.array([model.jnt_range[j][1] for j in joint_ids])
        # Servo gains, read back from the model (biasprm = [0, -kp, -kv]).
        self._kp = -model.actuator_biasprm[:6, 1].copy()
        self._kv = -model.actuator_biasprm[:6, 2].copy()
        self._q_cmd: Optional[np.ndarray] = None  # last joint target sent to the servos
        # Payload setting. A real arm controller is told the mass of what it carries and
        # adds the joint torques that hold that weight up, so its position servos do not
        # sag under the load. The environment sets this from the vacuum switch: the
        # nominal panel mass while the pad holds a panel, zero otherwise.
        self.payload_mass = 0.0
        self._wrist = scene.name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wrist3")
        self._payload_body = scene.name2id(model, mujoco.mjtObj.mjOBJ_BODY, "panel")
        self._jacp = np.zeros((3, model.nv))

    def reset(self) -> None:
        self._q_cmd = None
        self.payload_mass = 0.0

    def forward(self, q: np.ndarray) -> np.ndarray:
        """Tool pose for arm joint angles ``q`` (kinematics only)."""
        d = self._ik_data
        d.qpos[self._qadr] = q
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        return tf.make_T(d.site_xpos[self._site], d.site_xmat[self._site].reshape(3, 3))

    def solve(self, q_start: np.ndarray, T_target: np.ndarray) -> np.ndarray:
        """Joint angles that put the tool at ``T_target``, starting the search at ``q_start``."""
        q = np.array(q_start, dtype=float)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        for _ in range(self.max_iters):
            T = self.forward(q)
            err = np.concatenate(
                [T_target[:3, 3] - T[:3, 3], tf.mat_to_rotvec(T_target[:3, :3] @ T[:3, :3].T)]
            )
            if np.linalg.norm(err[:3]) < 1e-4 and np.linalg.norm(err[3:]) < 1e-3:
                break
            mujoco.mj_jacSite(self.model, self._ik_data, jacp, jacr, self._site)
            J = np.vstack([jacp[:, self._dadr], jacr[:, self._dadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + self.damping**2 * np.eye(6), err)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.q_low, self.q_high)
        # One control step should never ask a joint for a large jump (an IK branch flip).
        step = np.clip(q - q_start, -self.max_joint_step, self.max_joint_step)
        return np.clip(q_start + step, self.q_low, self.q_high)

    def payload_torque(self, data: mujoco.MjData) -> np.ndarray:
        """Arm joint torques that hold ``payload_mass`` up at the payload's centre of mass.

        The payload is welded to the wrist and isn't a child body of the arm,
        so the Jacobian is taken for the payload's centre of mass as a point moving
        with the wrist. The torque is J^T times the upward force m * g.
        """
        if self.payload_mass <= 0.0:
            return np.zeros(len(self._dadr))
        point = data.xipos[self._payload_body]
        mujoco.mj_jac(self.model, data, self._jacp, None, point, self._wrist)
        lift = -self.model.opt.gravity * self.payload_mass
        return self._jacp[:, self._dadr].T @ lift

    def track(
        self,
        data: mujoco.MjData,
        T_target: np.ndarray,
        on_substep: Optional[Callable[[mujoco.MjData], None]] = None,
    ) -> np.ndarray:
        """Run one control period: solve IK, then ramp the servos to the answer."""
        q_goal = self.solve(data.qpos[self._qadr].copy(), clamp_to_workspace(T_target))
        if self._q_cmd is None:
            self._q_cmd = data.ctrl[:6].copy()
        q_start = self._q_cmd
        # A position servo damps joint velocity, so on its own it trails a moving
        # target by (kv / kp) * velocity. Leading the command by that amount gives
        # torque = kp * (q_des - q) + kv * (qdot_des - qdot): damping on the
        # velocity error, with the servo's own torque limit still in force.
        lead = (self._kv / self._kp) * (q_goal - q_start) * scene.CONTROL_HZ
        for i in range(scene.SUBSTEPS):
            alpha = (i + 1) / scene.SUBSTEPS
            data.ctrl[:6] = (1.0 - alpha) * q_start + alpha * q_goal + lead
            # Refreshed every substep. Nothing else in the cell writes qfrc_applied on the
            # arm joints, so assigning it outright is safe.
            data.qfrc_applied[self._dadr] = self.payload_torque(data)
            mujoco.mj_step(self.model, data)
            if on_substep is not None:
                on_substep(data)
        data.ctrl[:6] = q_goal
        self._q_cmd = q_goal
        return q_goal
