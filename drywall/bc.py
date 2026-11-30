"""Behaviour cloning: supervised regression from observation to recorded action.

The loss is the mean squared error on the six motion numbers plus a weighted
binary cross-entropy on the suction choice. A tenth of the episodes are held
out for validation, split by whole episode so that neighbouring, nearly
identical steps of one episode never sit on both sides of the split. The
weights with the lowest validation loss are the ones returned, or with
``select_best=False`` the weights after the last step, as IQL keeps. The
history records the validation loss and its two parts, motion and suction,
at every check either way.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from .nets import ATTACHED, MLPPolicy, action_errors


@dataclass
class BCConfig:
    steps: int = 20000
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    suction_weight: float = 1.0
    val_fraction: float = 0.1
    release_weight: float = 1.0  # extra weight on the suction loss of release steps
    multiscale: bool = False  # multi-scale input features, see nets.features
    eval_every: int = 50  # steps between validation checks, so the best step is found with real resolution
    hidden: tuple = (256, 256)
    seed: int = 0
    select_best: bool = True  # return the weights with the lowest validation loss, or with False those after the last step


def split_episodes(episode_id: np.ndarray, val_fraction: float, seed: int):
    """Shuffle the episode ids and hold out a fraction of them. Returns (train ids, val ids)."""
    ids = np.unique(episode_id)
    ids = np.random.default_rng(seed).permutation(ids)
    n_val = int(round(val_fraction * len(ids)))
    if len(ids) > 1:
        n_val = min(max(n_val, 1 if val_fraction > 0 else 0), len(ids) - 1)
    else:
        n_val = 0
    return np.sort(ids[n_val:]), np.sort(ids[:n_val])


def bc_terms(policy: MLPPolicy, obs: torch.Tensor, actions: torch.Tensor, release_weight: float = 1.0):
    """The two parts of the loss: mean squared motion error and mean suction cross-entropy, release weight included."""
    motion_se, suction_bce = action_errors(policy, obs, actions, release_weight)
    return motion_se.mean(), suction_bce.mean()


def bc_loss(policy: MLPPolicy, obs: torch.Tensor, actions: torch.Tensor, suction_weight: float,
            release_weight: float = 1.0) -> torch.Tensor:
    motion, suction = bc_terms(policy, obs, actions, release_weight)
    return motion + suction_weight * suction


def release_weight_from_demos(obs, actions, cap: float = 30.0) -> float:
    """Held steps divided by release steps (held and labelled off), capped, to balance the rare release."""
    held = np.asarray(obs)[:, ATTACHED] > 0.5
    release = held & (np.asarray(actions)[:, 6] <= 0)
    return float(min(cap, held.sum() / max(release.sum(), 1)))


def train_bc(obs, actions, episode_id, cfg: BCConfig = BCConfig()):
    """Fit an MLPPolicy to (obs, action) pairs. Returns (policy, history)."""
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    train_ids, val_ids = split_episodes(np.asarray(episode_id), cfg.val_fraction, cfg.seed)
    in_val = np.isin(episode_id, val_ids)
    obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32))
    act_t = torch.as_tensor(np.asarray(actions, dtype=np.float32))
    train_obs, train_act = obs_t[~in_val], act_t[~in_val]
    val_obs, val_act = obs_t[in_val], act_t[in_val]

    policy = MLPPolicy(obs_t.shape[1], cfg.hidden, multiscale=cfg.multiscale)
    policy.normalizer.fit(train_obs)  # statistics from the training split only
    optim = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    eval_every = max(1, cfg.eval_every)
    history = {"step": [], "train_loss": [], "val_loss": [], "val_motion_se": [], "val_suction_ce": [],
               "best_step": 0, "best_val_loss": float("inf"), "select_best": cfg.select_best,
               "train_episodes": train_ids.tolist(), "val_episodes": val_ids.tolist()}
    best_state = copy.deepcopy(policy.state_dict())

    for step in range(1, cfg.steps + 1):
        idx = torch.randint(len(train_obs), (cfg.batch_size,), generator=gen)
        loss = bc_loss(policy, train_obs[idx], train_act[idx], cfg.suction_weight, cfg.release_weight)
        optim.zero_grad()
        loss.backward()
        optim.step()

        if step % eval_every == 0 or step == cfg.steps:
            with torch.no_grad():
                train_loss = bc_loss(policy, train_obs, train_act, cfg.suction_weight, cfg.release_weight).item()
                # With no validation episodes, fall back to the training data for model selection.
                motion, suction = bc_terms(policy, val_obs if len(val_obs) else train_obs,
                                           val_act if len(val_obs) else train_act, cfg.release_weight)
                val_loss = (motion + cfg.suction_weight * suction).item()
            history["step"].append(step)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_motion_se"].append(motion.item())
            history["val_suction_ce"].append(suction.item())
            if val_loss < history["best_val_loss"]:
                history["best_step"], history["best_val_loss"] = step, val_loss
                best_state = copy.deepcopy(policy.state_dict())

    if cfg.select_best:
        policy.load_state_dict(best_state)
    policy.eval()
    return policy, history
