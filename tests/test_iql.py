"""Implicit Q-Learning checked piece by piece and on tiny fixed datasets with known answers."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from drywall import iql
from drywall.bc import BCConfig, train_bc
from drywall.data import TransitionDataset
from drywall.iql import IQLConfig, awr_weights, expectile_loss, td_target, train_iql
from drywall.nets import MLPPolicy
from drywall.obs import OBS_DIM

SMALL = dict(hidden=(64, 64))



def test_expectile_loss_matches_hand_computed_values():
    diff = torch.tensor([1.0, -1.0])
    # tau weights the positive diff, 1 - tau the negative one: (0.8 * 1 + 0.2 * 1) / 2.
    assert expectile_loss(diff, 0.8).item() == pytest.approx(0.5)
    # Asymmetric diffs tell the two weights apart: (0.8 * 4 + 0.2 * 1) / 2.
    assert expectile_loss(torch.tensor([2.0, -1.0]), 0.8).item() == pytest.approx(1.7)
    # At tau = 0.5 the loss is half the mean squared error.
    d = torch.tensor([0.3, -2.0, 1.5, 0.0])
    assert expectile_loss(d, 0.5).item() == pytest.approx(0.5 * torch.mean(d**2).item())


def true_expectile(x: np.ndarray, tau: float) -> float:
    """Root of tau * sum(max(x - m, 0)) = (1 - tau) * sum(max(m - x, 0)), found by bisection."""
    lo, hi = float(x.min()), float(x.max())
    for _ in range(100):
        m = 0.5 * (lo + hi)
        balance = tau * np.sum(np.maximum(x - m, 0)) - (1 - tau) * np.sum(np.maximum(m - x, 0))
        lo, hi = (m, hi) if balance > 0 else (lo, m)
    return 0.5 * (lo + hi)


@pytest.mark.parametrize("tau", [0.5, 0.8, 0.95])
def test_minimising_expectile_loss_finds_the_true_expectile(tau):
    x = np.array([0.0, 0.2, 0.5, 1.0, 3.0, -1.0, 0.7])
    m = torch.zeros(1, requires_grad=True)
    optim = torch.optim.Adam([m], lr=0.05)
    for _ in range(1500):
        loss = expectile_loss(torch.tensor(x, dtype=torch.float32) - m, tau)
        optim.zero_grad()
        loss.backward()
        optim.step()
    assert m.item() == pytest.approx(true_expectile(x, tau), abs=2e-3)
    if tau > 0.5:
        assert m.item() > x.mean() + 0.05


def test_td_target_masks_bootstrap_only_on_termination():
    reward = torch.tensor([1.0, 1.0, 1.0])
    terminated = torch.tensor([True, False, False])
    next_v = torch.tensor([10.0, 10.0, 10.0])
    # The third row is a truncated step: it is not terminated, so it still bootstraps.
    out = td_target(reward, terminated, next_v, gamma=0.9)
    np.testing.assert_allclose(out.numpy(), [1.0, 10.0, 10.0], rtol=1e-6)


def test_awr_weights_grow_with_advantage_and_are_clipped():
    v = torch.zeros(5)
    q = torch.tensor([-1.0, 0.0, 0.5, 1.0, 10.0])
    w = awr_weights(q, v, beta=3.0, clip=100.0)
    assert w[1].item() == pytest.approx(1.0)
    assert torch.all(w[1:] >= w[:-1]) and w[3] > w[2] > w[1] > w[0]
    assert w[-1].item() == pytest.approx(100.0)
    assert not w.requires_grad



def one_step_bandit(n: int = 256) -> TransitionDataset:
    """One state. Motion +0.5 on the first dim pays 1, motion -0.5 pays 0. Every episode ends at once."""
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    eps = []
    for i in range(n):
        good = i % 2 == 0
        action = np.zeros(7, dtype=np.float32)
        action[0], action[6] = (0.5 if good else -0.5), 1.0
        eps.append({"obs": [obs], "actions": [action], "rewards": [1.0 if good else 0.0], "next_obs": [obs],
                    "terminated": [True], "truncated": [False], "success": good})
    return TransitionDataset.from_episodes(eps, meta={"toy": "bandit"})


@pytest.fixture(scope="module")
def bandit():
    ds = one_step_bandit()
    ds.validate()
    bc_policy, _ = train_bc(ds.obs, ds.actions, ds.episode_id, BCConfig(steps=800, val_fraction=0.0, **SMALL))
    iql_policy, history = train_iql(ds, IQLConfig(steps=3000, lr=1e-3, **SMALL), log_every=500)
    return ds, bc_policy, iql_policy, history


def test_bc_averages_the_two_bandit_actions(bandit):
    ds, bc_policy, _, _ = bandit
    a = bc_policy.act(ds.obs[0])
    print("bandit BC first motion dim:", a[0])
    assert abs(a[0]) < 0.1


def test_iql_prefers_the_rewarded_bandit_action_from_fixed_data(bandit):
    ds, _, iql_policy, history = bandit
    a = iql_policy.act(ds.obs[0])
    print("bandit IQL first motion dim:", a[0], "final mean V:", history["mean_v"][-1])
    assert a[0] > 0.3
    assert a[6] == 1.0
    # V is the 0.8-expectile of Q values {0, 1} in equal parts, which is exactly 0.8.
    assert history["mean_v"][-1] == pytest.approx(0.8, abs=0.08)


def test_history_has_every_logged_quantity(bandit):
    _, _, _, history = bandit
    keys = ["step", "q_loss", "v_loss", "policy_loss", "mean_q", "mean_v", "mean_adv", "mean_weight"]
    assert all(len(history[k]) == 6 for k in keys)
    assert history["step"] == [500, 1000, 1500, 2000, 2500, 3000]


def two_step_chain(n: int = 128) -> TransitionDataset:
    """From state A, motion +0.5 leads to G and -0.5 to B. Leaving G pays 1, leaving B pays 0."""
    state = {name: np.eye(OBS_DIM, dtype=np.float32)[k] for k, name in enumerate("AGB")}
    eps = []
    for i in range(n):
        good = i % 2 == 0
        first, second = np.zeros(7, np.float32), np.zeros(7, np.float32)
        first[0] = 0.5 if good else -0.5
        nxt = state["G"] if good else state["B"]
        eps.append({"obs": [state["A"], nxt], "actions": [first, second], "rewards": [0.0, 1.0 if good else 0.0],
                    "next_obs": [nxt, nxt], "terminated": [False, True], "truncated": [False, False],
                    "success": good})
    return TransitionDataset.from_episodes(eps), state


def test_chain_value_of_first_state_picks_up_bootstrapped_reward():
    ds, state = two_step_chain()
    ds.validate()
    gamma, tau = 0.9, 0.9
    _, history = train_iql(ds, IQLConfig(steps=3000, lr=1e-3, gamma=gamma, expectile=tau, **SMALL), log_every=1000)
    critics = history["critics"]
    with torch.no_grad():
        v = {k: critics.value(torch.as_tensor(s)[None]).item() for k, s in state.items()}
        good = torch.zeros(1, 7)
        good[0, 0] = 0.5
        q_good = critics.q_target(torch.as_tensor(state["A"])[None], good).item()
    print("chain V:", v, "Q(A, good):", q_good)
    assert v["G"] == pytest.approx(1.0, abs=0.05)
    assert q_good == pytest.approx(gamma * 1.0, abs=0.05)
    # Rewards at A are zero, so V(A) is all bootstrap: the tau-expectile of {gamma, 0} in equal parts is tau * gamma.
    assert v["A"] == pytest.approx(tau * gamma, abs=0.06)
    assert v["A"] > 0.5 * gamma + 0.2  # well above the plain average that SARSA would give



def test_policy_init_is_copied_and_left_untouched():
    ds = one_step_bandit(64)
    start = MLPPolicy(hidden=(32, 32))
    start.normalizer.fit(np.random.default_rng(0).normal(size=(50, OBS_DIM)))
    before = {k: v.clone() for k, v in start.state_dict().items()}
    probe = np.random.default_rng(1).normal(size=(5, OBS_DIM)).astype(np.float32)

    p0, _ = train_iql(ds, IQLConfig(steps=0, hidden=(32, 32)), policy_init=start)
    assert p0 is not start
    for o in probe:
        np.testing.assert_array_equal(p0.act(o), start.act(o))

    p1, _ = train_iql(ds, IQLConfig(steps=30, hidden=(32, 32)), policy_init=start)
    assert all(torch.equal(before[k], v) for k, v in start.state_dict().items())
    assert not all(torch.equal(before[k], v) for k, v in p1.state_dict().items())


def test_same_seed_gives_identical_results():
    ds = two_step_chain(16)[0]
    cfg = IQLConfig(steps=40, batch_size=32, hidden=(32, 32), seed=5)
    (a, ha), (b, hb) = train_iql(ds, cfg, log_every=10), train_iql(ds, cfg, log_every=10)
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    for key in ["q_loss", "v_loss", "policy_loss", "mean_q"]:
        assert ha[key] == hb[key]
    c, _ = train_iql(ds, IQLConfig(steps=40, batch_size=32, hidden=(32, 32), seed=6), log_every=10)
    assert not all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), c.state_dict().values()))


def test_iql_never_touches_the_simulator():
    banned = ["gymnasium", "mujoco", "drywall.env", "drywall.scene"]
    source = Path(iql.__file__).read_text()
    assert not any(name in source for name in banned)
    # Importing the module in a fresh interpreter must not pull any simulator code in.
    code = "import sys, drywall.iql\nprint([m for m in sys.modules if m.split('.')[0] in ('gymnasium', 'mujoco') or m in ('drywall.env', 'drywall.scene')])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=Path(iql.__file__).parents[1])
    assert out.stdout.strip() == "[]"
    assert "env" not in train_iql.__code__.co_varnames[: train_iql.__code__.co_argcount]


def test_policy_loss_with_beta_zero_is_exactly_the_bc_loss():
    """At beta = 0 every weight is 1, so the IQL policy loss must reduce to the BC objective."""
    from drywall.bc import bc_loss

    rng = np.random.default_rng(0)
    n = 64
    obs = rng.normal(size=(n, OBS_DIM)).astype(np.float32)
    actions = np.clip(rng.normal(scale=0.5, size=(n, 7)), -1, 1).astype(np.float32)
    actions[:, 6] = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    eps = [{"obs": [o], "actions": [a], "rewards": [0.0], "next_obs": [o], "terminated": [True],
            "truncated": [False], "success": False} for o, a in zip(obs, actions)]
    ds = TransitionDataset.from_episodes(eps)
    torch.manual_seed(0)
    start = MLPPolicy(hidden=(32, 32))
    start.normalizer.fit(obs)
    cfg = IQLConfig(steps=1, batch_size=n, beta=0.0, suction_weight=0.7, hidden=(32, 32), seed=3)
    _, history = train_iql(ds, cfg, policy_init=start, log_every=1)

    # Same batch as the first training step: the trainer draws it from a generator seeded with cfg.seed.
    idx = torch.randint(n, (n,), generator=torch.Generator().manual_seed(cfg.seed))
    expected = bc_loss(start, torch.as_tensor(obs)[idx], torch.as_tensor(actions)[idx], cfg.suction_weight).item()
    assert history["policy_loss"][0] == pytest.approx(expected, rel=1e-5)


def test_policy_loss_with_beta_zero_matches_bc_with_release_weight_and_multiscale():
    from drywall.bc import bc_loss

    rng = np.random.default_rng(1)
    n = 64
    obs = rng.normal(size=(n, OBS_DIM)).astype(np.float32)
    obs[:, 28] = (np.arange(n) % 2).astype(np.float32)
    actions = np.clip(rng.normal(scale=0.5, size=(n, 7)), -1, 1).astype(np.float32)
    actions[:, 6] = np.where(np.arange(n) % 4 < 2, 1.0, -1.0)
    eps = [{"obs": [o], "actions": [a], "rewards": [0.0], "next_obs": [o], "terminated": [True],
            "truncated": [False], "success": False} for o, a in zip(obs, actions)]
    ds = TransitionDataset.from_episodes(eps)
    torch.manual_seed(0)
    start = MLPPolicy(hidden=(32, 32), multiscale=True)
    start.normalizer.fit(obs)
    cfg = IQLConfig(steps=1, batch_size=n, beta=0.0, suction_weight=0.7, release_weight=6.0, multiscale=True,
                    hidden=(32, 32), seed=3)
    _, history = train_iql(ds, cfg, policy_init=start, log_every=1)
    idx = torch.randint(n, (n,), generator=torch.Generator().manual_seed(cfg.seed))
    expected = bc_loss(start, torch.as_tensor(obs)[idx], torch.as_tensor(actions)[idx], cfg.suction_weight,
                       release_weight=cfg.release_weight).item()
    assert history["policy_loss"][0] == pytest.approx(expected, rel=1e-5)
    assert history["critics"].v[0].in_features == 47 and history["critics"].q1[0].in_features == 47 + 7


def test_critics_and_policy_must_agree_on_inputs():
    ds = one_step_bandit(8)
    with pytest.raises(ValueError):
        train_iql(ds, IQLConfig(steps=1, hidden=(8,), multiscale=True), policy_init=MLPPolicy(hidden=(8,)))


def test_the_matched_bc_control_uses_the_iql_recipe_with_beta_zero():
    from dataclasses import asdict

    from drywall.experiment import IQL_SETTINGS, iql_run_config

    iql = iql_run_config(steps=50000, release_weight=30.0, seed=1)
    matched = iql_run_config(steps=50000, release_weight=30.0, seed=1, beta=0.0)
    assert IQL_SETTINGS == dict(expectile=0.9, beta=3.0, reward_scale=1.0)
    # The configuration printed by the reported 04_train_iql.py run, seed apart.
    assert iql == IQLConfig(steps=50000, batch_size=256, lr=3e-4, gamma=0.99, expectile=0.9, beta=3.0, adv_clip=100.0,
                            polyak=0.005, suction_weight=1.0, release_weight=30.0, multiscale=True, hidden=(256, 256),
                            reward_scale=1.0, seed=1)
    diff = {k for k, v in asdict(iql).items() if asdict(matched)[k] != v}
    assert diff == {"beta"} and matched.beta == 0.0
