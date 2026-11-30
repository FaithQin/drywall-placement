"""Handheld demonstrations in a UMI-style raw format, and their conversion to robot data.

A handheld recording device gives the gripper's pose in its own SLAM world
frame, a continuous gripper width, timestamps at its own uneven rate and
whatever the camera saw, with no robot and no commands. This module stores
that raw format and turns it into the observations and normalised actions the
policies train on.

The conversion assumes the handheld tool is the robot's tool, the wall target
is visible in the demo and known in the robot cell so both frames can be
aligned on it, the panel pose stream stands in for processed camera images,
and the person stayed within the robot's reach and speed (the synthetic demos
meet all of these by construction, and the design notes list them in full).
Action labels are the motion achieved between two control steps, because a
handheld demo has no commands to copy. Tool positions are clamped to the
workspace box and labels clipped to the action limits, and an episode is
dropped once too many of its steps needed more than a small change. Suction is
read from the width with a threshold, and since the width follows the
demonstrator's decision to grasp or let go, the label on a step is the command
given on that step.

The module uses only numpy and the pose helpers, so it runs on recordings from
a real device without the simulator installed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from . import transforms as tf
from .obs import OBS_DIM, encode_obs

# Shared with the Cartesian controller. cartesian.py needs only numpy, so this module
# stays free of the simulator.
from .cartesian import WORKSPACE_HIGH, WORKSPACE_LOW, apply_delta, delta_between  # noqa: F401



@dataclass
class RawDemo:
    """One episode as a handheld device would deliver it after SLAM."""

    t: np.ndarray  # (K,) seconds, about 50 Hz with jitter
    T_world_tool: np.ndarray  # (K, 4, 4) gripper pose in the device's world frame
    gripper_width: np.ndarray  # (K,) metres, 0.08 open down to 0.0 closed
    T_world_panel: np.ndarray  # (K, 4, 4) object pose seen by the device camera
    T_world_target: np.ndarray  # (4, 4) wall target from a fiducial seen in the demo
    success: bool
    episode_id: int


def _check_poses(name: str, T: np.ndarray, tol: float) -> None:
    R = T[..., :3, :3]
    gram = np.swapaxes(R, -1, -2) @ R
    if np.max(np.abs(gram - np.eye(3)), initial=0.0) > tol or np.any(np.linalg.det(R) < 0.0):
        raise ValueError(f"{name}: rotation blocks are not orthonormal rotations (tolerance {tol})")
    if np.max(np.abs(T[..., 3, :] - [0.0, 0.0, 0.0, 1.0]), initial=0.0) > tol:
        raise ValueError(f"{name}: bottom row of a pose must be [0, 0, 0, 1]")


def validate_raw(demo: RawDemo, tol: float = 1e-4) -> None:
    """Raise ``ValueError`` with a clear message if ``demo`` does not match the raw schema."""
    t = np.asarray(demo.t)
    if t.ndim != 1:
        raise ValueError(f"t must have shape (K,), got {t.shape}")
    K = len(t)
    if K < 2:
        raise ValueError(f"a demo needs at least 2 samples, got {K}")
    expected = {
        "T_world_tool": (K, 4, 4),
        "gripper_width": (K,),
        "T_world_panel": (K, 4, 4),
        "T_world_target": (4, 4),
    }
    for name, shape in expected.items():
        value = np.asarray(getattr(demo, name))
        if value.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} contains non-finite values")
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0.0):
        raise ValueError("timestamps must be finite and strictly increasing")
    if np.any(np.asarray(demo.gripper_width) < 0.0):
        raise ValueError("gripper_width must not be negative")
    for name in ("T_world_tool", "T_world_panel", "T_world_target"):
        _check_poses(name, np.asarray(getattr(demo, name), dtype=float), tol)


_PER_SAMPLE = ("t", "T_world_tool", "gripper_width", "T_world_panel")


def save_raw(demos, path, meta=None) -> None:
    """Write demos to one ``.npz`` that loads with ``allow_pickle=False``.

    Per-sample arrays are concatenated over episodes, and ``episode_start``
    (length E + 1) marks where each episode begins and the last one ends.
    """
    for d in demos:
        validate_raw(d)
    lengths = [len(d.t) for d in demos]
    arrays = {name: np.concatenate([np.asarray(getattr(d, name), dtype=float) for d in demos]) for name in _PER_SAMPLE}
    np.savez(
        path,
        **arrays,
        episode_start=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
        T_world_target=np.stack([np.asarray(d.T_world_target, dtype=float) for d in demos]),
        success=np.array([bool(d.success) for d in demos]),
        episode_id=np.array([int(d.episode_id) for d in demos], dtype=np.int64),
        meta=np.array(json.dumps(meta or {})),
    )


def load_raw(path):
    """Read a file written by ``save_raw``. Returns ``(demos, meta)``."""
    with np.load(path, allow_pickle=False) as z:
        start = z["episode_start"]
        demos = [
            RawDemo(
                **{name: z[name][start[e] : start[e + 1]] for name in _PER_SAMPLE},
                T_world_target=z["T_world_target"][e],
                success=bool(z["success"][e]),
                episode_id=int(z["episode_id"][e]),
            )
            for e in range(len(start) - 1)
        ]
        meta = json.loads(str(z["meta"]))
    return demos, meta



@dataclass
class ConversionConfig:
    control_hz: float = 10.0
    max_dpos: float = 0.05  # metres per step, same as the environment
    max_drot: float = 0.15  # radians per step, same as the environment
    width_threshold: float = 0.04  # metres, below this the hand counts as closed
    workspace_low: np.ndarray = field(default_factory=lambda: WORKSPACE_LOW.copy())
    workspace_high: np.ndarray = field(default_factory=lambda: WORKSPACE_HIGH.copy())
    max_touched_fraction: float = 0.10
    # A step counts as clipped only if a label exceeded the box by more than this fraction. Labels are
    # still clipped to [-1, 1] either way. The count exists to drop demonstrations the robot cannot
    # reproduce, and a step a few percent over the box is one it can reproduce: the arm's achieved
    # motion on a full-size commanded step already lands a percent or two either side of it.
    clip_tolerance: float = 0.05


@dataclass
class ConvertedEpisode:
    t: np.ndarray  # (M,) time of each control step
    T_base_tool: np.ndarray  # (M + 1, 4, 4) resampled and clamped tool poses
    T_base_panel: np.ndarray  # (M + 1, 4, 4) resampled panel poses
    obs: np.ndarray  # (M, 29) float32
    actions: np.ndarray  # (M, 7) float32
    n_action_clipped: int
    n_workspace_clamped: int
    touched_fraction: float
    kept: bool
    success: bool
    episode_id: int


def resample_poses(t, T, t_new) -> np.ndarray:
    """Poses at times ``t_new``, interpolated between the two recorded samples around each one.

    Positions are interpolated linearly. Orientations follow the shortest
    rotation from the earlier sample to the later one at constant rate (slerp),
    computed by scaling the rotation vector of that relative rotation.
    """
    t, T, t_new = np.asarray(t, float), np.asarray(T, float), np.asarray(t_new, float)
    if t_new.min() < t[0] - 1e-9 or t_new.max() > t[-1] + 1e-9:
        raise ValueError("resample_poses does not extrapolate outside the recorded time span")
    t_new = np.clip(t_new, t[0], t[-1])
    i = np.clip(np.searchsorted(t, t_new, side="right") - 1, 0, len(t) - 2)
    alpha = (t_new - t[i]) / (t[i + 1] - t[i])
    out = np.tile(np.eye(4), (len(t_new), 1, 1))
    out[:, :3, 3] = (1.0 - alpha)[:, None] * T[i, :3, 3] + alpha[:, None] * T[i + 1, :3, 3]
    for n, (k, a) in enumerate(zip(i, alpha)):
        R0, R1 = T[k, :3, :3], T[k + 1, :3, :3]
        out[n, :3, :3] = R0 @ tf.rotvec_to_mat(a * tf.mat_to_rotvec(R0.T @ R1))
    return out


def convert_episode(demo: RawDemo, T_base_target: np.ndarray, cfg: ConversionConfig = ConversionConfig()) -> ConvertedEpisode:
    """Turn one raw demo into robot observations and normalised actions."""
    validate_raw(demo)
    T_base_target = np.asarray(T_base_target, dtype=float)

    # 1. Frame alignment. The wall target is the landmark both frames share.
    T_base_world = T_base_target @ tf.inv_T(demo.T_world_target)
    T_tool = T_base_world @ demo.T_world_tool
    T_panel = T_base_world @ demo.T_world_panel

    # 2. Resample onto a regular control grid that starts at the first timestamp.
    dt = 1.0 / cfg.control_hz
    M = int(np.floor((demo.t[-1] - demo.t[0]) / dt + 1e-9))
    if M < 1:
        raise ValueError("demo is shorter than one control period")
    t_grid = np.minimum(demo.t[0] + dt * np.arange(M + 1), demo.t[-1])
    T_tool = resample_poses(demo.t, T_tool, t_grid)
    T_panel = resample_poses(demo.t, T_panel, t_grid)
    width = np.interp(t_grid, demo.t, demo.gripper_width)

    # 5, first half. Clamp tool positions to the workspace box, before the action
    # labels are computed, so that they describe motion the robot is able to make.
    pos = T_tool[:, :3, 3]
    outside = np.any((pos < cfg.workspace_low) | (pos > cfg.workspace_high), axis=1)
    T_tool[:, :3, 3] = np.clip(pos, cfg.workspace_low, cfg.workspace_high)
    clamped = outside[:-1] | outside[1:]  # a step is touched if either end was moved

    # 3. Relative actions: the achieved tool-frame motion over each step.
    actions = np.zeros((M, 7))
    for k in range(M):
        dpos, drot = delta_between(T_tool[k], T_tool[k + 1])
        actions[k, :3] = dpos / cfg.max_dpos
        actions[k, 3:6] = drot / cfg.max_drot

    # 5, second half. Clip each component to the action box, and count the step only if it was
    # more than clip_tolerance outside it.
    clipped = np.any(np.abs(actions[:, :6]) > 1.0 + cfg.clip_tolerance, axis=1)
    actions[:, :6] = np.clip(actions[:, :6], -1.0, 1.0)

    # 4. Gripper mapping. A closed hand at the end of the step means suction on.
    closed = width < cfg.width_threshold
    actions[:, 6] = np.where(closed[1:], 1.0, -1.0)

    # 6. Observations with the environment's own layout.
    obs = np.zeros((M, OBS_DIM), dtype=np.float32)
    for k in range(M):
        suction_cmd = k > 0 and actions[k - 1, 6] > 0.0
        obs[k] = encode_obs(T_tool[k], T_panel[k], T_base_target, suction_cmd, bool(closed[k]))

    touched = float(np.mean(clipped | clamped))
    return ConvertedEpisode(
        t=t_grid[:-1],
        T_base_tool=T_tool,
        T_base_panel=T_panel,
        obs=obs,
        actions=actions.astype(np.float32),
        n_action_clipped=int(clipped.sum()),
        n_workspace_clamped=int(clamped.sum()),
        touched_fraction=touched,
        kept=touched <= cfg.max_touched_fraction,
        success=bool(demo.success),
        episode_id=int(demo.episode_id),
    )


def convert(demos, T_base_targets, cfg: ConversionConfig = ConversionConfig()) -> dict:
    """Convert every demo, drop the over-touched ones, and stack the rest step by step.

    ``T_base_targets`` is one (4, 4) target for all demos or one per demo. The
    per-episode arrays ``episode_success``, ``kept`` and ``demo_episode_id``
    cover every input demo in order. The per-step arrays cover kept demos only.
    """
    targets = np.asarray(T_base_targets, dtype=float)
    if targets.ndim == 2:
        targets = np.broadcast_to(targets, (len(demos), 4, 4))
    episodes = [convert_episode(d, T, cfg) for d, T in zip(demos, targets)]
    kept = [e for e in episodes if e.kept]
    steps_in = sum(len(e.t) for e in episodes)

    def stack(parts, width, dtype):
        return np.concatenate(parts).astype(dtype) if parts else np.zeros((0, width), dtype)

    return {
        "obs": stack([e.obs for e in kept], OBS_DIM, np.float32),
        "actions": stack([e.actions for e in kept], 7, np.float32),
        "episode_id": stack([np.full(len(e.t), e.episode_id) for e in kept], 0, np.int32).reshape(-1),
        "step": stack([np.arange(len(e.t)) for e in kept], 0, np.int32).reshape(-1),
        "episode_success": np.array([e.success for e in episodes], dtype=bool),
        "kept": np.array([e.kept for e in episodes], dtype=bool),
        "demo_episode_id": np.array([e.episode_id for e in episodes], dtype=np.int32),
        "stats": {
            "episodes_in": len(episodes),
            "episodes_kept": len(kept),
            "total_steps": sum(len(e.t) for e in kept),
            "steps_in": steps_in,
            "frac_clipped": sum(e.n_action_clipped for e in episodes) / max(steps_in, 1),
            "frac_clamped": sum(e.n_workspace_clamped for e in episodes) / max(steps_in, 1),
        },
    }



@dataclass
class SynthesisConfig:
    pos_noise: float = 0.0005  # metres, per axis, on every recorded pose
    rot_noise: float = 0.002  # radians, per axis, on every recorded pose
    time_jitter: float = 0.002  # seconds, uniform, on every interior timestamp
    drop_frame_prob: float = 0.02  # chance that an interior sample is missing
    open_width: float = 0.08
    width_noise: float = 0.001
    width_ramp_s: float = 0.15  # time the hand takes to open or close
    device_hz: float = 50.0
    world_tilt: float = 0.05  # radians, largest tilt of the SLAM frame's up axis
    world_offset: float = 3.0  # metres, largest offset of the SLAM origin per axis


def random_world_frame(rng: np.random.Generator, cfg: SynthesisConfig = SynthesisConfig()) -> np.ndarray:
    """A SLAM-like ``T_world_base``: any yaw, a small tilt and a metre-scale offset."""
    yaw = rng.uniform(-np.pi, np.pi)
    heading = rng.uniform(0.0, 2.0 * np.pi)
    tilt_axis = np.array([np.cos(heading), np.sin(heading), 0.0])
    R = tf.rot_z(yaw) @ tf.rotvec_to_mat(tilt_axis * rng.uniform(0.0, cfg.world_tilt))
    return tf.make_T(rng.uniform(-cfg.world_offset, cfg.world_offset, 3), R)


def _width_signal(t_sim, suction_cmd, t, cfg: SynthesisConfig) -> np.ndarray:
    """Width at times ``t`` for a hand that follows the suction command, ramping at every switch.

    ``suction_cmd[i]`` is the command in force at simulation sample ``i``. A
    command holds over a whole control step, so it changes right after the
    last sample of the old one, which is the start of the step that changes
    it. The ramp starts there and lasts ``width_ramp_s``: closing begins when
    the command turns on, opening when it turns off. A switch during a ramp
    turns it around from wherever it had got to. The ramp is not centred on the
    switch, because a centred ramp sits on the threshold at the switch itself.
    """
    cmd = np.asarray(suction_cmd, dtype=bool)
    ramp = max(cfg.width_ramp_s, 1e-6)
    knot_t, knot_closed = [float(t_sim[0])], [float(cmd[0])]  # fraction closed, piecewise linear
    for i in np.flatnonzero(cmd[1:] != cmd[:-1]):
        start, goal = float(t_sim[i]), float(cmd[i + 1])
        level = float(np.interp(start, knot_t, knot_closed))
        while knot_t and knot_t[-1] >= start:
            knot_t.pop()
            knot_closed.pop()
        knot_t += [start, start + abs(goal - level) * ramp + 1e-12]
        knot_closed += [level, goal]
    closed = np.interp(t, knot_t, knot_closed)
    return cfg.open_width * (1.0 - closed)


def synthesize_raw(
    trace: dict,
    T_base_target: np.ndarray,
    success: bool,
    episode_id: int,
    rng: np.random.Generator,
    cfg: SynthesisConfig = SynthesisConfig(),
) -> RawDemo:
    """Make a simulated rollout look like handheld device output.

    ``trace`` holds ``t`` (K,), ``T_base_tool`` and ``T_base_panel`` (K, 4, 4)
    and ``suction_cmd`` (K,), the suction command in force at each sample. The
    hand width follows that command, the demonstrator's decision to grasp,
    because closing the hand is what causes the grasp. The result is sampled at about
    ``device_hz`` with jittered and missing timestamps, carries small pose
    noise and a ramped, noisy width signal, and has every pose expressed in a
    random world frame. The first and last timestamps are kept exact so the
    converted grid lines up with the simulation steps.
    """
    t_sim = np.asarray(trace["t"], dtype=float)
    n = int(round((t_sim[-1] - t_sim[0]) * cfg.device_hz)) + 1
    t = np.linspace(t_sim[0], t_sim[-1], n)
    t[1:-1] += rng.uniform(-cfg.time_jitter, cfg.time_jitter, n - 2)
    keep = np.ones(n, dtype=bool)
    keep[1:-1] = rng.random(n - 2) >= cfg.drop_frame_prob
    t = t[keep]

    T_world_base = random_world_frame(rng, cfg)

    def as_recorded(T_base):
        T = resample_poses(t_sim, T_base, t)
        T[:, :3, 3] += rng.normal(0.0, cfg.pos_noise, (len(t), 3))
        for k in range(len(t)):
            T[k, :3, :3] = T[k, :3, :3] @ tf.rotvec_to_mat(rng.normal(0.0, cfg.rot_noise, 3))
        return T_world_base @ T

    width = _width_signal(t_sim, trace["suction_cmd"], t, cfg) + rng.normal(0.0, cfg.width_noise, len(t))
    demo = RawDemo(
        t=t,
        T_world_tool=as_recorded(np.asarray(trace["T_base_tool"], dtype=float)),
        gripper_width=np.clip(width, 0.0, None),
        T_world_panel=as_recorded(np.asarray(trace["T_base_panel"], dtype=float)),
        T_world_target=T_world_base @ np.asarray(T_base_target, dtype=float),
        success=bool(success),
        episode_id=int(episode_id),
    )
    validate_raw(demo)
    return demo
