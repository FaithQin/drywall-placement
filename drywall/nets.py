"""Small networks shared by behaviour cloning and offline RL.

The policy maps the 29 number observation to the 7 number action. The six
motion numbers come out of a tanh so they always sit inside the action box.
Suction is an on or off choice, so the network gives one logit for it and
``act`` turns that into +1 or -1.

The task needs 5 cm moves and 1 mm decisions from the same numbers. After
standardisation a few millimetres of placement error is a few hundredths of a
unit, too small to resolve. With ``multiscale=True`` the networks also see the
relative panel and target positions through tanh at a 5 cm and a 5 mm scale and
the target rotation error at a fine scale. The extra inputs are fixed functions
of the observation with no parameters, so the observation itself is unchanged.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .obs import OBS_DIM, OBS_LAYOUT

MOTION_DIM = 6
ACTION_DIM = 7

_SLICES = {item.name: item.slice for item in OBS_LAYOUT}
ATTACHED = _SLICES["attached"].start
COARSE, FINE = 0.05, 0.005  # metres (and rot6d units): the two zoom levels
IDENTITY_6D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)  # rot6d of the identity rotation
MULTISCALE_EXTRA = 18


def feature_dim(obs_dim: int, multiscale: bool) -> int:
    return obs_dim + (MULTISCALE_EXTRA if multiscale else 0)


def features(obs: torch.Tensor, normalizer: "Normalizer", multiscale: bool) -> torch.Tensor:
    """Network input: the standardised observation, plus the multi-scale extras when asked for.

    Shared by the policy and the critics so they always see the same inputs.
    """
    z = normalizer(obs)
    if not multiscale:
        return z
    extra = []
    for name in ("panel_pos_tool", "target_pos_panel"):
        p = obs[..., _SLICES[name]]
        extra += [torch.tanh(p / COARSE), torch.tanh(p / FINE)]
    r = obs[..., _SLICES["target_rot6d_panel"]] - torch.tensor(IDENTITY_6D, dtype=obs.dtype)
    extra.append(torch.tanh(r / COARSE))
    return torch.cat([z, *extra], dim=-1)


def mlp(in_dim: int, hidden, out_dim: int) -> nn.Sequential:
    """Fully connected ReLU network with the given hidden widths."""
    layers, width = [], in_dim
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU()]
        width = h
    layers.append(nn.Linear(width, out_dim))
    return nn.Sequential(*layers)


class Normalizer(nn.Module):
    """Shift and scale inputs by statistics fitted once from data."""

    def __init__(self, dim: int, min_std: float = 1e-3):
        super().__init__()
        self.min_std = min_std
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def fit(self, x) -> "Normalizer":
        x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        self.mean.copy_(x.mean(dim=0))
        # Entries that never change (flags, constant poses) would divide by zero, so floor the std.
        self.std.copy_(x.std(dim=0, unbiased=False).clamp(min=self.min_std))
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class MLPPolicy(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, hidden=(256, 256), multiscale: bool = False):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden = tuple(int(h) for h in hidden)
        self.multiscale = bool(multiscale)
        self.normalizer = Normalizer(obs_dim)
        self.net = mlp(feature_dim(obs_dim, self.multiscale), self.hidden, ACTION_DIM)

    def forward(self, obs: torch.Tensor):
        """Return (motion in [-1, 1] of shape (B, 6), suction logit of shape (B,))."""
        out = self.net(features(obs, self.normalizer, self.multiscale))
        return torch.tanh(out[..., :MOTION_DIM]), out[..., MOTION_DIM]

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32)).reshape(1, self.obs_dim)
        motion, logit = self(obs_t)
        suction = 1.0 if logit.item() > 0 else -1.0
        return np.append(motion[0].numpy(), suction).astype(np.float32)

    def save(self, path) -> None:
        torch.save({"obs_dim": self.obs_dim, "hidden": list(self.hidden), "multiscale": self.multiscale,
                    "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path) -> "MLPPolicy":
        ckpt = torch.load(path, weights_only=True)
        policy = cls(obs_dim=ckpt["obs_dim"], hidden=tuple(ckpt["hidden"]), multiscale=ckpt.get("multiscale", False))
        policy.load_state_dict(ckpt["state_dict"])
        return policy


def action_errors(policy: MLPPolicy, obs: torch.Tensor, actions: torch.Tensor, release_weight: float = 1.0):
    """Per-sample imitation errors: squared motion error (B, 6) and suction cross-entropy (B,).

    The suction target is 1 where the recorded action's last entry is positive.
    Letting go of a held panel is rare in the data (one step per episode), so
    the cross-entropy of those steps, attached in the observation and labelled
    off, is multiplied by ``release_weight``.
    """
    motion, logit = policy(obs)
    motion_se = (motion - actions[:, :MOTION_DIM]) ** 2
    suction_target = (actions[:, MOTION_DIM] > 0).float()
    suction_bce = F.binary_cross_entropy_with_logits(logit, suction_target, reduction="none")
    if release_weight != 1.0:
        release = (obs[:, ATTACHED] > 0.5) & (suction_target < 0.5)
        suction_bce = torch.where(release, release_weight * suction_bce, suction_bce)
    return motion_se, suction_bce
