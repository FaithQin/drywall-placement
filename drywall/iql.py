"""Implicit Q-Learning (Kostrikov, Nair and Levine, 2021, arXiv 2110.06169) on a fixed dataset.

Training only ever reads stored transitions. There is no simulator here and no
rollout, which is what makes this offline RL. Three things are learned side by
side, one gradient step each per batch:

* V(s), fitted by expectile regression to the target critics' values of the
  dataset actions (the paper's value loss, Eqn. 5). An upper expectile tracks
  the best actions in the data.
* Twin critics Q1(s, a), Q2(s, a), fitted to r + gamma * V(s') (the paper's Q
  loss, Eqn. 6), with slowly moving target copies.
* The policy, fitted by advantage-weighted regression to the dataset actions
  (the paper's policy loss, Eqn. 7), so it copies the good actions more.

No step ever evaluates Q at an action that is not in the dataset.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from .data import TransitionDataset
from .nets import ACTION_DIM, MLPPolicy, Normalizer, action_errors, feature_dim, features, mlp


@dataclass
class IQLConfig:
    steps: int = 50000
    batch_size: int = 256
    lr: float = 3e-4
    gamma: float = 0.99
    expectile: float = 0.8
    beta: float = 3.0
    adv_clip: float = 100.0
    polyak: float = 0.005
    suction_weight: float = 1.0
    release_weight: float = 1.0  # as in BCConfig, so beta = 0 is still exactly behaviour cloning
    multiscale: bool = False  # multi-scale input features for the policy and the critics
    hidden: tuple = (256, 256)
    reward_scale: float = 1.0
    seed: int = 0


def expectile_loss(diff: torch.Tensor, tau: float) -> torch.Tensor:
    """Asymmetric squared loss L2_tau(u) = |tau - 1(u < 0)| * u^2, averaged (Section 4.1 of the paper)."""
    weight = torch.abs(tau - (diff < 0).float())
    return (weight * diff**2).mean()


def td_target(reward: torch.Tensor, terminated: torch.Tensor, next_v: torch.Tensor, gamma: float) -> torch.Tensor:
    """r + gamma * (1 - terminated) * V(s'), the regression target in the Q loss (Eqn. 6).

    Only a real ending (placed or dropped) stops the bootstrap. A step cut by the
    time limit is not terminated, so its future value still counts.
    """
    return reward + gamma * (1.0 - terminated.float()) * next_v


def awr_weights(q: torch.Tensor, v: torch.Tensor, beta: float, clip: float) -> torch.Tensor:
    """exp(beta * (Q - V)) from the policy loss (Eqn. 7), capped at ``clip`` and cut from the graph."""
    return torch.exp(beta * (q - v)).clamp(max=clip).detach()


class Critics(nn.Module):
    """V, the twin Q networks and their target copies, all reading normalised observations."""

    def __init__(self, obs_dim: int, hidden, multiscale: bool = False):
        super().__init__()
        self.multiscale = bool(multiscale)
        self.normalizer = Normalizer(obs_dim)
        width = feature_dim(obs_dim, self.multiscale)
        self.v = mlp(width, hidden, 1)
        self.q1 = mlp(width + ACTION_DIM, hidden, 1)
        self.q2 = mlp(width + ACTION_DIM, hidden, 1)
        self.q1_target = copy.deepcopy(self.q1).requires_grad_(False)
        self.q2_target = copy.deepcopy(self.q2).requires_grad_(False)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v(features(obs, self.normalizer, self.multiscale)).squeeze(-1)

    def q(self, obs: torch.Tensor, act: torch.Tensor):
        x = torch.cat([features(obs, self.normalizer, self.multiscale), act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def q_target(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Smaller of the two target critics (the clipped double Q trick the paper uses for V and the policy)."""
        x = torch.cat([features(obs, self.normalizer, self.multiscale), act], dim=-1)
        return torch.minimum(self.q1_target(x), self.q2_target(x)).squeeze(-1)

    @torch.no_grad()
    def update_targets(self, polyak: float) -> None:
        """Polyak averaging: target <- (1 - polyak) * target + polyak * online."""
        for online, target in [(self.q1, self.q1_target), (self.q2, self.q2_target)]:
            for p, p_t in zip(online.parameters(), target.parameters()):
                p_t.mul_(1.0 - polyak).add_(polyak * p)


def train_iql(
    dataset: TransitionDataset,
    cfg: IQLConfig = IQLConfig(),
    policy_init: Optional[MLPPolicy] = None,
    log_every: int = 1000,
):
    """Run IQL on a fixed dataset. Returns (policy, history).

    ``history`` holds the logged curves as lists, plus the trained ``Critics``
    under the key ``"critics"`` for inspection.
    """
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    obs = torch.as_tensor(dataset.obs)
    act = torch.as_tensor(dataset.actions)
    rew = torch.as_tensor(dataset.rewards) * cfg.reward_scale
    next_obs = torch.as_tensor(dataset.next_obs)
    term = torch.as_tensor(dataset.terminated)

    if policy_init is not None and policy_init.multiscale != cfg.multiscale:
        raise ValueError("the starting policy and cfg.multiscale disagree on the network inputs")
    critics = Critics(obs.shape[1], cfg.hidden, cfg.multiscale)
    critics.normalizer.fit(obs)
    if policy_init is not None:
        policy = copy.deepcopy(policy_init)  # weights and normaliser, so the caller's policy is never changed
    else:
        policy = MLPPolicy(obs.shape[1], cfg.hidden, multiscale=cfg.multiscale)
        policy.normalizer.fit(obs)
    policy.train()

    v_optim = torch.optim.Adam(critics.v.parameters(), lr=cfg.lr)
    q_optim = torch.optim.Adam([*critics.q1.parameters(), *critics.q2.parameters()], lr=cfg.lr)
    pi_optim = torch.optim.Adam(policy.parameters(), lr=cfg.lr)

    keys = ["step", "q_loss", "v_loss", "policy_loss", "mean_q", "mean_v", "mean_adv", "mean_weight"]
    history = {k: [] for k in keys}

    for step in range(1, cfg.steps + 1):
        idx = torch.randint(len(obs), (cfg.batch_size,), generator=gen)
        o, a, r, o2, done = obs[idx], act[idx], rew[idx], next_obs[idx], term[idx]

        # Value loss (Eqn. 5): expectile regression of V(s) toward min target Q(s, a) on dataset actions only.
        with torch.no_grad():
            q_t = critics.q_target(o, a)
        v = critics.value(o)
        v_loss = expectile_loss(q_t - v, cfg.expectile)
        v_optim.zero_grad()
        v_loss.backward()
        v_optim.step()

        # Q loss (Eqn. 6): plain squared TD error toward r + gamma * (1 - terminated) * V(s').
        with torch.no_grad():
            target = td_target(r, done, critics.value(o2), cfg.gamma)
        q1, q2 = critics.q(o, a)
        q_loss = 0.5 * (((target - q1) ** 2).mean() + ((target - q2) ** 2).mean())
        q_optim.zero_grad()
        q_loss.backward()
        q_optim.step()
        critics.update_targets(cfg.polyak)

        # Policy loss (Eqn. 7): advantage-weighted regression onto the dataset action.
        # The paper maximises w * log pi(a | s). For a Gaussian with fixed variance,
        # -log pi is the squared error up to a constant, so weighted squared error on the
        # motion is the same weighted maximum likelihood with a simpler head. Suction is a
        # Bernoulli choice, whose negative log-likelihood is the cross-entropy.
        adv = q_t - v.detach()
        w = awr_weights(q_t, v.detach(), cfg.beta, cfg.adv_clip)
        motion_se, suction_bce = action_errors(policy, o, a, cfg.release_weight)
        # The motion error is averaged over the six motion numbers, as in bc_loss, so at beta = 0
        # this is exactly the behaviour cloning objective.
        pi_loss = (w * (motion_se.mean(dim=1) + cfg.suction_weight * suction_bce)).mean()
        pi_optim.zero_grad()
        pi_loss.backward()
        pi_optim.step()

        if step % log_every == 0:
            values = [step, q_loss.item(), v_loss.item(), pi_loss.item(), q_t.mean().item(), v.mean().item(),
                      adv.mean().item(), w.mean().item()]
            for k, x in zip(keys, values):
                history[k].append(x)

    policy.eval()
    history["critics"] = critics
    return policy, history
