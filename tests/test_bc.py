"""Behaviour cloning and the policy network, checked on synthetic data with a known answer."""

import numpy as np
import pytest
import torch

from drywall.bc import BCConfig, train_bc
from drywall.nets import MLPPolicy, Normalizer
from drywall.obs import OBS_DIM

FAST = dict(hidden=(64, 64), batch_size=128)


def linear_sign_data(episodes: int, steps: int, seed: int):
    """Motion is a fixed linear map of the observation, suction is the sign of one entry."""
    rng = np.random.default_rng(seed)
    W = np.random.default_rng(123).normal(scale=0.15, size=(OBS_DIM, 6))
    obs = rng.normal(size=(episodes * steps, OBS_DIM)).astype(np.float32)
    motion = np.clip(obs @ W, -0.95, 0.95)
    suction = np.where(obs[:, 7] > 0, 1.0, -1.0)[:, None]
    actions = np.concatenate([motion, suction], axis=1).astype(np.float32)
    episode_id = np.repeat(np.arange(episodes), steps).astype(np.int32)
    return obs, actions, episode_id


@pytest.fixture(scope="module")
def fitted():
    obs, actions, ep = linear_sign_data(episodes=80, steps=50, seed=0)
    policy, history = train_bc(obs, actions, ep, BCConfig(steps=1500, lr=3e-3, **FAST))
    return policy, history, ep


def test_bc_fits_linear_plus_sign_mapping_on_fresh_inputs(fitted):
    policy, _, _ = fitted
    obs, actions, _ = linear_sign_data(episodes=5, steps=100, seed=99)
    pred = np.stack([policy.act(o) for o in obs])
    motion_mse = float(np.mean((pred[:, :6] - actions[:, :6]) ** 2))
    suction_acc = float(np.mean(pred[:, 6] == actions[:, 6]))
    assert motion_mse < 0.01, motion_mse
    assert suction_acc > 0.95, suction_acc


def test_validation_split_is_by_episode(fitted):
    _, history, ep = fitted
    train, val = set(history["train_episodes"]), set(history["val_episodes"])
    assert train.isdisjoint(val)
    assert train | val == set(np.unique(ep).tolist())
    assert len(val) == 8  # 10 percent of 80 episodes


def test_history_records_losses_and_best_step(fitted):
    _, history, _ = fitted
    assert len(history["step"]) == len(history["train_loss"]) == len(history["val_loss"]) > 5
    best = int(np.argmin(history["val_loss"]))
    assert history["best_step"] == history["step"][best]
    assert history["best_val_loss"] == pytest.approx(history["val_loss"][best])
    assert history["val_loss"][-1] < history["val_loss"][0]


def weights(policy: MLPPolicy) -> list:
    return [t.clone() for t in policy.state_dict().values()]


def test_same_seed_same_weights_and_different_seed_differs():
    obs, actions, ep = linear_sign_data(episodes=10, steps=20, seed=1)
    a, _ = train_bc(obs, actions, ep, BCConfig(steps=60, seed=3, **FAST))
    b, _ = train_bc(obs, actions, ep, BCConfig(steps=60, seed=3, **FAST))
    c, _ = train_bc(obs, actions, ep, BCConfig(steps=60, seed=4, **FAST))
    assert all(torch.equal(x, y) for x, y in zip(weights(a), weights(b)))
    assert not all(torch.equal(x, y) for x, y in zip(weights(a), weights(c)))


def test_act_returns_bounded_motion_and_binary_suction():
    policy = MLPPolicy(hidden=(32, 32))
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = policy.act(rng.normal(scale=50.0, size=OBS_DIM).astype(np.float32))
        assert a.shape == (7,) and a.dtype == np.float32
        assert np.all(np.abs(a[:6]) <= 1.0)
        assert a[6] in (-1.0, 1.0)


def test_checkpoint_round_trip_loads_with_weights_only(tmp_path):
    policy = MLPPolicy(hidden=(32, 16))
    rng = np.random.default_rng(0)
    data = rng.normal(loc=3.0, scale=2.0, size=(100, OBS_DIM))
    policy.normalizer.fit(data)
    path = tmp_path / "policy.pt"
    policy.save(path)
    torch.load(path, weights_only=True)  # raises if anything needs pickle
    back = MLPPolicy.load(path)
    assert back.hidden == (32, 16)
    for o in data[:10]:
        np.testing.assert_array_equal(policy.act(o), back.act(o))


def test_normalizer_floors_std_for_constant_inputs():
    norm = Normalizer(3)
    norm.fit(np.array([[1.0, 2.0, 0.0], [3.0, 2.0, 0.0]]))
    np.testing.assert_allclose(norm.mean.numpy(), [2.0, 2.0, 0.0])
    np.testing.assert_allclose(norm.std.numpy(), [1.0, 1e-3, 1e-3])


def test_validation_is_checked_every_eval_every_steps():
    obs, actions, ep = linear_sign_data(episodes=10, steps=20, seed=2)
    assert BCConfig().eval_every == 50
    _, history = train_bc(obs, actions, ep, BCConfig(steps=230, eval_every=50, **FAST))
    assert history["step"] == [50, 100, 150, 200, 230]  # the last step is always checked
    _, history = train_bc(obs, actions, ep, BCConfig(steps=40, eval_every=50, **FAST))
    assert history["step"] == [40]


from drywall import transforms as tf  # noqa: E402
from drywall.bc import bc_loss, release_weight_from_demos  # noqa: E402
from drywall.nets import action_errors, feature_dim, features  # noqa: E402
from drywall.obs import OBS_LAYOUT, encode_obs  # noqa: E402

ATTACHED = [i for i in OBS_LAYOUT if i.name == "attached"][0].start


def release_batch(n=40, seed=0):
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(n, OBS_DIM)).astype(np.float32)
    obs[:, ATTACHED] = (np.arange(n) % 2).astype(np.float32)  # held on odd rows
    actions = np.clip(rng.normal(scale=0.4, size=(n, 7)), -1, 1).astype(np.float32)
    actions[:, 6] = np.where(np.arange(n) % 4 < 2, 1.0, -1.0)  # rows 0 and 1 on, 2 and 3 off, repeating
    return torch.as_tensor(obs), torch.as_tensor(actions)


def test_release_weight_scales_only_held_steps_labelled_off():
    torch.manual_seed(0)
    policy = MLPPolicy(hidden=(16,))
    obs, actions = release_batch()
    m1, b1 = action_errors(policy, obs, actions)
    m5, b5 = action_errors(policy, obs, actions, release_weight=5.0)
    release = (obs[:, ATTACHED] > 0.5) & (actions[:, 6] < 0)
    assert release.sum() == 10
    torch.testing.assert_close(b5[release], 5.0 * b1[release])
    torch.testing.assert_close(b5[~release], b1[~release])
    torch.testing.assert_close(m5, m1)
    assert bc_loss(policy, obs, actions, 1.0, release_weight=5.0) > bc_loss(policy, obs, actions, 1.0)


def test_release_weight_from_demos_is_held_over_release_steps_capped():
    obs = np.zeros((10, OBS_DIM), np.float32)
    obs[2:, ATTACHED] = 1.0  # 8 held steps
    actions = np.ones((10, 7), np.float32)
    actions[[5, 9], 6] = -1.0  # two releases while held
    assert release_weight_from_demos(obs, actions) == 4.0
    actions[5, 6] = 1.0
    assert release_weight_from_demos(obs, actions, cap=6.0) == 6.0


def near_wall_obs(gap: float) -> np.ndarray:
    T_target = tf.make_T([0.745, 0.0, 0.85], tf.rot_y(np.pi / 2))
    T_panel = T_target @ tf.make_T([0.003, -0.002, gap], np.eye(3))
    T_tool = T_panel @ tf.make_T([0.0, 0.0, 0.005], tf.rot_x(np.pi))
    return encode_obs(T_tool, T_panel, T_target, True, True)


def test_multiscale_features_resolve_a_two_millimetre_gap():
    assert feature_dim(OBS_DIM, False) == 29 and feature_dim(OBS_DIM, True) == 47
    policy = MLPPolicy(multiscale=True)
    spread = np.random.default_rng(0).normal(scale=0.24, size=(500, OBS_DIM)).astype(np.float32)
    policy.normalizer.fit(spread)
    a, b = (torch.as_tensor(near_wall_obs(g))[None] for g in (0.001, 0.003))
    fa, fb = features(a, policy.normalizer, True), features(b, policy.normalizer, True)
    assert fa.shape == (1, 47)
    assert torch.max(torch.abs(fb[:, :29] - fa[:, :29])) < 0.05  # standardised inputs barely move
    assert torch.max(torch.abs(fb[:, 29:] - fa[:, 29:])) > 0.3  # the fine zoom sees it
    torch.testing.assert_close(features(a, policy.normalizer, False), fa[:, :29])


def test_multiscale_features_follow_the_named_layout():
    obs = torch.as_tensor(near_wall_obs(0.002))[None]
    norm = Normalizer(OBS_DIM)  # identity scaling
    f = features(obs, norm, True)[0, 29:].numpy()
    s = {i.name: i.slice for i in OBS_LAYOUT}
    p, q, r = obs[0, s["panel_pos_tool"]].numpy(), obs[0, s["target_pos_panel"]].numpy(), obs[0, s["target_rot6d_panel"]].numpy()
    expected = np.concatenate([np.tanh(p / 0.05), np.tanh(p / 0.005), np.tanh(q / 0.05), np.tanh(q / 0.005),
                               np.tanh((r - np.array([1, 0, 0, 0, 1, 0])) / 0.05)])
    np.testing.assert_allclose(f, expected, atol=1e-6)
    np.testing.assert_allclose(tf.mat_to_rot6d(np.eye(3)), [1, 0, 0, 0, 1, 0])


def test_multiscale_switch_is_saved_in_the_checkpoint(tmp_path):
    policy = MLPPolicy(hidden=(16,), multiscale=True)
    assert policy.net[0].in_features == 47
    policy.save(tmp_path / "p.pt")
    back = MLPPolicy.load(tmp_path / "p.pt")
    assert back.multiscale and back.net[0].in_features == 47
    o = near_wall_obs(0.002)
    np.testing.assert_array_equal(policy.act(o), back.act(o))
    plain = MLPPolicy(hidden=(16,))
    assert not plain.multiscale and plain.net[0].in_features == 29


def test_bc_trains_with_both_switches():
    obs, actions, ep = linear_sign_data(episodes=6, steps=20, seed=4)
    policy, _ = train_bc(obs, actions, ep, BCConfig(steps=20, release_weight=3.0, multiscale=True, **FAST))
    assert policy.multiscale


from dataclasses import replace  # noqa: E402


def noise_labels(episodes: int, steps: int, seed: int):
    """Actions drawn at random, unrelated to the observation, so the held-out loss rises as the network memorises."""
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(episodes * steps, OBS_DIM)).astype(np.float32)
    actions = np.clip(rng.normal(scale=0.5, size=(episodes * steps, 7)), -0.95, 0.95).astype(np.float32)
    actions[:, 6] = np.where(rng.random(episodes * steps) > 0.5, 1.0, -1.0)
    return obs, actions, np.repeat(np.arange(episodes), steps).astype(np.int32)


def same_weights(a: MLPPolicy, b: MLPPolicy) -> bool:
    return all(torch.equal(x, y) for x, y in zip(weights(a), weights(b)))


def test_select_best_false_returns_the_weights_after_the_last_step():
    assert BCConfig().select_best is True
    obs, actions, ep = noise_labels(episodes=10, steps=20, seed=5)
    cfg = BCConfig(steps=200, eval_every=10, lr=3e-3, **FAST)
    best, h_best = train_bc(obs, actions, ep, cfg)
    final, h_final = train_bc(obs, actions, ep, replace(cfg, select_best=False))
    assert h_best["best_step"] < cfg.steps  # the two rules have to disagree for the check to mean anything
    # References built without the switch: one check at the last step, and a run that stops at the best step.
    only_last, h_last = train_bc(obs, actions, ep, replace(cfg, eval_every=cfg.steps))
    stop_at_best, _ = train_bc(obs, actions, ep, replace(cfg, steps=h_best["best_step"], eval_every=h_best["best_step"]))
    assert h_last["step"] == [cfg.steps]
    assert same_weights(final, only_last)
    assert same_weights(best, stop_at_best)
    assert not same_weights(best, final)
    # The switch changes the returned weights only, never the training run or what the history records.
    assert h_final["step"] == h_best["step"] and h_final["val_loss"] == h_best["val_loss"]
    assert h_final["best_step"] == h_best["best_step"]


def test_history_splits_the_validation_loss_into_motion_and_suction():
    obs, actions, ep = linear_sign_data(episodes=10, steps=20, seed=6)
    cfg = BCConfig(steps=120, eval_every=40, suction_weight=2.0, release_weight=3.0, select_best=False, **FAST)
    policy, h = train_bc(obs, actions, ep, cfg)
    assert len(h["val_motion_se"]) == len(h["val_suction_ce"]) == len(h["step"]) == 3
    for loss, motion, suction in zip(h["val_loss"], h["val_motion_se"], h["val_suction_ce"]):
        assert loss == pytest.approx(motion + 2.0 * suction, rel=1e-5)
    # The last entries are the errors of the returned final weights on the held-out episodes, release weight included.
    val = np.isin(ep, h["val_episodes"])
    with torch.no_grad():
        motion_se, suction_bce = action_errors(policy, torch.as_tensor(obs[val]), torch.as_tensor(actions[val]), 3.0)
    assert h["val_motion_se"][-1] == pytest.approx(motion_se.mean().item(), rel=1e-5)
    assert h["val_suction_ce"][-1] == pytest.approx(suction_bce.mean().item(), rel=1e-5)
