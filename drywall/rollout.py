"""Running any policy through the environment and collecting the results as a dataset.

A policy is anything with ``act(obs) -> action``. If it also has
``reset(rng)``, that is called at the start of each episode with a generator
derived from the episode seed, the same way ``scripted.run_episode`` does it,
so an episode is fully fixed by its seed.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from .data import TransitionDataset
from .env import DrywallEnv, EnvConfig

FAILURE_TYPES = ("success", "no_grasp", "dropped_in_transit", "dropped_at_wall", "timeout_holding", "timeout_other")
AT_WALL_DIST = 0.10  # metres: a release this close to the target counts as a drop at the wall


def classify_failure(success, dropped, ever_attached, attached_at_end, release_pos_err) -> str:
    """Name how an episode ended. ``release_pos_err`` is the panel to target distance just before release."""
    if success:
        return "success"
    if not ever_attached:
        return "no_grasp"
    if dropped:
        if release_pos_err is not None and release_pos_err <= AT_WALL_DIST:
            return "dropped_at_wall"
        return "dropped_in_transit"
    if attached_at_end:
        return "timeout_holding"
    return "timeout_other"


@dataclass
class EpisodeResult:
    obs: np.ndarray  # (T, 29)
    actions: np.ndarray  # (T, 7), the actions sent to the environment, after noise and clipping
    rewards: np.ndarray  # (T,)
    next_obs: np.ndarray  # (T, 29)
    terminated: np.ndarray  # (T,)
    truncated: np.ndarray  # (T,)
    T_base_target: np.ndarray  # (4, 4) the episode's wall target
    trace: Optional[dict]  # concatenated env trace when trace_hz > 0, plus the suction command per sample
    frames: Optional[list]  # rendered images when record_frames is set
    summary: dict


def _yaw(T: np.ndarray) -> float:
    return math.atan2(T[1, 0], T[0, 0])


def mean_action_change(actions: np.ndarray) -> Optional[float]:
    """Mean size of the step to step change in the six motion numbers, the smoothness measure.

    ``None`` for an episode shorter than two steps, which has no change to measure.
    """
    actions = np.asarray(actions)
    if len(actions) < 2:
        return None
    return float(np.mean(np.linalg.norm(np.diff(actions[:, :6].astype(np.float64), axis=0), axis=1)))


def run_policy_episode(env: DrywallEnv, policy, seed: int, explore_noise: float = 0.0,
                       noise_rng: Optional[np.random.Generator] = None, record_frames: bool = False) -> EpisodeResult:
    """Roll one episode. Gaussian ``explore_noise`` is added to the six motion numbers before clipping."""
    obs, info = env.reset(seed=seed)
    if hasattr(policy, "reset"):
        policy.reset(np.random.default_rng([seed, 1]))
    if explore_noise > 0 and noise_rng is None:
        noise_rng = np.random.default_rng([seed, 2])
    start = info["privileged"]
    T_panel0, T_target = start["T_base_panel"], start["T_base_target"]

    rows = {k: [] for k in ("obs", "actions", "rewards", "next_obs", "terminated", "truncated")}
    traces = [info["trace"]] if "trace" in info else None
    frames = [env.render()] if record_frames else None
    ever_attached = collision = force_violation = False
    peak_force, release_pos_err = 0.0, None
    contact_at_release, release_speed = False, None
    prev_pos_err = info["pos_err"]

    while True:
        action = np.asarray(policy.act(obs), dtype=np.float32).copy()
        if explore_noise > 0:
            action[:6] += noise_rng.normal(0.0, explore_noise, 6).astype(np.float32)
        action = np.clip(action, -1.0, 1.0)
        was_attached, before = info["attached"], info
        next_obs, reward, terminated, truncated, info = env.step(action)
        if was_attached and not info["attached"]:
            # Release happens at the start of a step, so the pose before it is the one from the previous step.
            # That step's end state is also what the policy saw when it chose to let go: whether the panel
            # touched the wall during it, and how fast the panel was moving at its end.
            release_pos_err = prev_pos_err
            contact_at_release = bool(before["wall_contact"]) if rows["actions"] else False
            release_speed = float(np.linalg.norm(before["privileged"]["panel_velocity"][:3]))
        for k, v in zip(rows, (obs, action, reward, next_obs, terminated, truncated)):
            rows[k].append(v)
        ever_attached |= info["attached"]
        collision |= info["collision"]
        force_violation |= info["force_violation"]
        peak_force = max(peak_force, info["wall_force"])
        prev_pos_err = info["pos_err"]
        if traces is not None:
            traces.append(info["trace"])
        if record_frames:
            frames.append(env.render())
        obs = next_obs
        if terminated or truncated:
            break

    trace = None
    if traces is not None:
        trace = {k: np.concatenate([t[k] for t in traces]) for k in traces[0]}
        # The suction command in force at each sample: none at reset, then each step's own command,
        # which holds for every sample taken during that step.
        cmd = [np.zeros(len(traces[0]["t"]), dtype=bool)]
        cmd += [np.full(len(tr["t"]), a[6] > 0) for tr, a in zip(traces[1:], rows["actions"])]
        trace["suction_cmd"] = np.concatenate(cmd)
    arrays = {k: np.asarray(v) for k, v in rows.items()}
    summary = {
        "seed": int(seed),
        "success": bool(info["success"]),
        "dropped": bool(info["dropped"]),
        "steps": len(arrays["rewards"]),
        "pos_err": float(info["pos_err"]),
        "rot_err": float(info["rot_err"]),
        "release_pos_err": None if release_pos_err is None else float(release_pos_err),
        "collision": bool(collision),
        "force_violation": bool(force_violation),
        "peak_wall_force": float(peak_force),
        "return": float(np.sum(arrays["rewards"])),
        "panel_mass": float(start["panel_mass"]),
        "panel_xyz": [float(x) for x in T_panel0[:3, 3]],
        "panel_yaw": _yaw(T_panel0),
        "target_xyz": [float(x) for x in T_target[:3, 3]],
        "failure_type": classify_failure(info["success"], info["dropped"], ever_attached, info["attached"],
                                         release_pos_err),
        "contact_at_release": contact_at_release,
        "release_speed": release_speed,
        "mean_action_change": mean_action_change(arrays["actions"]),
    }
    return EpisodeResult(**arrays, T_base_target=T_target, trace=trace, frames=frames, summary=summary)


def collect(env_cfg: EnvConfig, make_policy, seeds, explore_noise: float = 0.0, source: str = "unnamed"):
    """Run ``make_policy()`` once per seed. Returns ``(TransitionDataset, list of summaries)``."""
    env = DrywallEnv(env_cfg)
    policy = make_policy()
    episodes, summaries = [], []
    for seed in seeds:
        r = run_policy_episode(env, policy, int(seed), explore_noise=explore_noise)
        episodes.append({"obs": r.obs, "actions": r.actions, "rewards": r.rewards, "next_obs": r.next_obs,
                         "terminated": r.terminated, "truncated": r.truncated, "success": r.summary["success"]})
        summaries.append(r.summary)
    env.close()
    meta = {
        "source": source,
        "seeds": [int(s) for s in seeds],
        "explore_noise": float(explore_noise),
        "env_cfg": asdict(env_cfg),
        "episodes": summaries,
    }
    return TransitionDataset.from_episodes(episodes, meta=meta), summaries
