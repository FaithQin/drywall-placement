"""TransitionDataset checked on small datasets built by hand."""

import json
import zipfile

import numpy as np
import pytest

from drywall.data import TransitionDataset
from drywall.obs import OBS_DIM


def episode(length: int, rewards, success: bool, end: str = "terminated", seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    terminated = np.zeros(length, dtype=bool)
    truncated = np.zeros(length, dtype=bool)
    (terminated if end == "terminated" else truncated)[-1] = True
    return {
        "obs": rng.normal(size=(length, OBS_DIM)),
        "actions": rng.uniform(-1, 1, size=(length, 7)),
        "rewards": np.asarray(rewards, dtype=float),
        "next_obs": rng.normal(size=(length, OBS_DIM)),
        "terminated": terminated,
        "truncated": truncated,
        "success": success,
    }


def two_episodes() -> TransitionDataset:
    """Episode 0: three steps, returns 6, placed. Episode 1: two steps, returns -1, cut by the step limit."""
    eps = [
        episode(3, [1.0, 2.0, 3.0], success=True, end="terminated", seed=1),
        episode(2, [-1.0, 0.0], success=False, end="truncated", seed=2),
    ]
    return TransitionDataset.from_episodes(eps, meta={"source": ["scripted", "noisy"], "seeds": [1, 2]})


def test_from_episodes_builds_valid_dataset_with_expected_layout():
    ds = two_episodes()
    ds.validate()
    assert len(ds) == 5
    assert ds.num_episodes == 2
    np.testing.assert_array_equal(ds.episode_id, [0, 0, 0, 1, 1])
    np.testing.assert_array_equal(ds.step, [0, 1, 2, 0, 1])
    assert ds.obs.dtype == np.float32 and ds.actions.dtype == np.float32
    assert ds.episode_id.dtype == np.int32 and ds.terminated.dtype == bool


def test_summary_numbers_match_hand_computation():
    s = two_episodes().summary()
    assert s["transitions"] == 5
    assert s["episodes"] == 2
    assert s["success_rate"] == pytest.approx(0.5)
    assert s["mean_return"] == pytest.approx((6.0 - 1.0) / 2)
    assert s["mean_length"] == pytest.approx(2.5)


def test_save_load_round_trip_without_pickle(tmp_path):
    ds = two_episodes()
    path = tmp_path / "toy.npz"
    ds.save(path)
    # Every stored array must load with pickling switched off.
    with np.load(path, allow_pickle=False) as raw:
        for key in raw.files:
            assert raw[key].dtype != object
    with zipfile.ZipFile(path) as zf:
        assert all(name.endswith(".npy") for name in zf.namelist())
    back = TransitionDataset.load(path)
    for name in ["obs", "actions", "rewards", "next_obs", "terminated", "truncated", "episode_id", "step", "episode_success"]:
        a, b = getattr(ds, name), getattr(back, name)
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)
    assert back.meta == ds.meta
    assert json.loads(json.dumps(back.meta)) == back.meta


def test_concat_renumbers_episodes_and_keeps_both_metas():
    a, b = two_episodes(), two_episodes()
    both = a.concat(b)
    both.validate()
    assert len(both) == 10 and both.num_episodes == 4
    np.testing.assert_array_equal(both.episode_id, [0, 0, 0, 1, 1, 2, 2, 2, 3, 3])
    np.testing.assert_array_equal(both.episode_success, [True, False, True, False])
    assert both.meta["parts"] == [a.meta, b.meta]
    # The inputs are left alone.
    np.testing.assert_array_equal(b.episode_id, [0, 0, 0, 1, 1])


def corrupt(kind: str) -> TransitionDataset:
    ds = two_episodes()
    if kind == "obs_shape":
        ds.obs = ds.obs[:, :-1]
    elif kind == "obs_dtype":
        ds.obs = ds.obs.astype(np.float64)
    elif kind == "length_mismatch":
        ds.rewards = ds.rewards[:-1]
    elif kind == "non_finite":
        ds.rewards[1] = np.nan
    elif kind == "action_range":
        ds.actions[0, 2] = 1.5
    elif kind == "both_flags":
        ds.truncated[2] = True
    elif kind == "unfinished_episode":
        ds.truncated[4] = False
    elif kind == "early_end":
        ds.terminated[0] = True
    elif kind == "step_restart":
        ds.step[3] = 1
    elif kind == "episode_success_length":
        ds.episode_success = ds.episode_success[:1]
    elif kind == "episode_ids_gap":
        ds.episode_id[3:] = 5
    return ds


@pytest.mark.parametrize(
    "kind",
    [
        "obs_shape",
        "obs_dtype",
        "length_mismatch",
        "non_finite",
        "action_range",
        "both_flags",
        "unfinished_episode",
        "early_end",
        "step_restart",
        "episode_success_length",
        "episode_ids_gap",
    ],
)
def test_validate_rejects_malformed_dataset(kind):
    with pytest.raises(ValueError):
        corrupt(kind).validate()
