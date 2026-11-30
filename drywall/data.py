"""Transition dataset shared by data collection, behaviour cloning and offline RL.

Transitions are stored flat, one row per control step, with episodes laid out
one after another. Episode ids run 0, 1, 2, ... in order and ``step`` counts
from 0 inside each episode. The whole dataset is one ``.npz`` file with plain
arrays only, and the free-form metadata travels as a JSON string, so loading
never needs pickle.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .obs import OBS_DIM

ACTION_DIM = 7

# Field name, dtype and trailing shape of each per-transition array.
_ROW_FIELDS = {
    "obs": (np.float32, (OBS_DIM,)),
    "actions": (np.float32, (ACTION_DIM,)),
    "rewards": (np.float32, ()),
    "next_obs": (np.float32, (OBS_DIM,)),
    "terminated": (np.bool_, ()),
    "truncated": (np.bool_, ()),
    "episode_id": (np.int32, ()),
    "step": (np.int32, ()),
}


@dataclass
class TransitionDataset:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: np.ndarray
    terminated: np.ndarray  # success or drop: the value after this step is zero
    truncated: np.ndarray  # the step limit cut the episode: the value after this step still counts
    episode_id: np.ndarray
    step: np.ndarray
    episode_success: np.ndarray
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.rewards)

    @property
    def num_episodes(self) -> int:
        return len(self.episode_success)

    @classmethod
    def from_episodes(cls, episodes: list, meta: dict | None = None) -> "TransitionDataset":
        """Build from per-episode dicts with keys obs, actions, rewards, next_obs, terminated, truncated, success."""
        parts = {name: [] for name in _ROW_FIELDS}
        for i, ep in enumerate(episodes):
            length = len(ep["rewards"])
            for name in ["obs", "actions", "rewards", "next_obs", "terminated", "truncated"]:
                parts[name].append(np.asarray(ep[name]))
            parts["episode_id"].append(np.full(length, i))
            parts["step"].append(np.arange(length))
        arrays = {name: np.concatenate(parts[name]).astype(dtype) for name, (dtype, _) in _ROW_FIELDS.items()}
        success = np.array([bool(ep["success"]) for ep in episodes], dtype=bool)
        return cls(**arrays, episode_success=success, meta=dict(meta or {}))

    def validate(self) -> None:
        """Raise ValueError if any field breaks the layout described in the module docstring."""
        n = len(self)
        for name, (dtype, shape) in _ROW_FIELDS.items():
            arr = getattr(self, name)
            if arr.shape != (n, *shape):
                raise ValueError(f"{name} has shape {arr.shape}, expected {(n, *shape)}")
            if arr.dtype != dtype:
                raise ValueError(f"{name} has dtype {arr.dtype}, expected {np.dtype(dtype)}")
        for name in ["obs", "actions", "rewards", "next_obs"]:
            if not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"{name} contains NaN or inf")
        if np.any(np.abs(self.actions) > 1.0):
            raise ValueError("actions must lie in [-1, 1]")
        if np.any(self.terminated & self.truncated):
            raise ValueError("a transition cannot be both terminated and truncated")
        if self.episode_success.dtype != np.bool_:
            raise ValueError(f"episode_success has dtype {self.episode_success.dtype}, expected bool")
        if n == 0:
            return

        # A new episode starts wherever the id changes. Ids must count up by one.
        starts = np.r_[True, self.episode_id[1:] != self.episode_id[:-1]]
        ids_in_order = self.episode_id[starts]
        if not np.array_equal(ids_in_order, np.arange(len(ids_in_order))):
            raise ValueError("episode ids must be 0, 1, 2, ... with each episode stored contiguously")
        if self.episode_success.shape != (len(ids_in_order),):
            raise ValueError(f"episode_success has shape {self.episode_success.shape}, expected ({len(ids_in_order)},)")

        # Steps restart at 0 for each episode and then count up by one.
        expected_step = np.arange(n) - np.maximum.accumulate(np.where(starts, np.arange(n), 0))
        if not np.array_equal(self.step, expected_step):
            raise ValueError("step must restart at 0 for each episode and count up by one")

        # Exactly the last step of each episode carries an end flag.
        ends = np.r_[starts[1:], True]
        done = self.terminated | self.truncated
        if not np.array_equal(done, ends):
            raise ValueError("every episode must end with terminated or truncated on its last step and nowhere else")

    def save(self, path) -> None:
        arrays = {name: getattr(self, name) for name in _ROW_FIELDS}
        np.savez(path, **arrays, episode_success=self.episode_success, meta=np.array(json.dumps(self.meta)))

    @classmethod
    def load(cls, path) -> "TransitionDataset":
        with np.load(path, allow_pickle=False) as raw:
            arrays = {name: raw[name] for name in [*_ROW_FIELDS, "episode_success"]}
            meta = json.loads(str(raw["meta"]))
        return cls(**arrays, meta=meta)

    def concat(self, other: "TransitionDataset") -> "TransitionDataset":
        """Append ``other`` after this dataset, shifting its episode ids so they stay unique."""
        arrays = {name: np.concatenate([getattr(self, name), getattr(other, name)]) for name in _ROW_FIELDS}
        arrays["episode_id"] = np.concatenate([self.episode_id, other.episode_id + self.num_episodes]).astype(np.int32)
        success = np.concatenate([self.episode_success, other.episode_success])
        return TransitionDataset(**arrays, episode_success=success, meta={"parts": [self.meta, other.meta]})

    def summary(self) -> dict:
        returns = np.bincount(self.episode_id, weights=self.rewards, minlength=self.num_episodes)
        lengths = np.bincount(self.episode_id, minlength=self.num_episodes)
        return {
            "transitions": len(self),
            "episodes": self.num_episodes,
            "success_rate": float(np.mean(self.episode_success)) if self.num_episodes else 0.0,
            "mean_return": float(np.mean(returns)) if self.num_episodes else 0.0,
            "mean_length": float(np.mean(lengths)) if self.num_episodes else 0.0,
        }
