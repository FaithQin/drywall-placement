"""Seeds, conditions and run sizes for the experiments, kept in one place.

Every episode in the project is started from a seed taken from one of the
ranges below, and the ranges never overlap. Demonstrations, the offline
dataset, hyperparameter selection and the final test each have their own
block, so no episode can serve two purposes. The test seeds may only be used
by the final evaluation, and ``check_split`` is the guard that enforces it.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .env import EnvConfig

DEMO_SEEDS = range(1000, 2000)
OFFLINE_SEEDS = range(2000, 5000)
VAL_SEEDS = range(5000, 5050)
TEST_SEEDS = range(9000, 9100)
TEST2_SEEDS = range(9100, 9200)  # run once, after the main results, by 07_supplementary.py only
TRAIN_SEEDS = (0, 1, 2)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Learning rate for every behaviour cloning model. Chosen by 02_train_bc.py --select on the held-out
# demo validation loss of the 50 demo set (see results/bc_selection.md), never by rollouts.
BC_LR = 3e-4
BC_LR_CANDIDATES = (1e-3, 3e-4)

# The policy variant used for every model in the study, chosen by 02_train_bc.py --ladder on the nominal
# validation seeds (see results/bc_selection.md). The release weight is computed from the demonstrations.
USE_RELEASE_WEIGHT = True
MULTISCALE = True
RELEASE_WEIGHT_CAP = 30.0
DEMO_ACTION_NOISE = 0.03  # scripted demonstrator noise when collecting the demonstrations

# IQL settings for every reported IQL run. Chosen on validation seeds only: reward scale by the weight
# diagnostic, expectile and beta by 04_train_iql.py --select on the randomized validation seeds with
# training seed 0 (see results/iql_selection.md).
IQL_SETTINGS = dict(expectile=0.9, beta=3.0, reward_scale=1.0)

# Strict success also needs the panel to move slower than this, in m/s, at the end of the step before
# release. Set above the fastest release of the scripted controller without noise on development seeds
# 0 to 49 in the nominal and randomized conditions, which belong to no other block.
RELEASE_SPEED_LIMIT = 0.10  # scripted maximum 0.059 m/s over those 100 episodes
DEV_SEEDS = range(0, 50)


def check_split(seeds, split: str) -> None:
    """Raise ValueError unless every seed belongs to the named split.

    ``split="val"`` is for anything that informs a choice (hyperparameters,
    variants, diagnosis) and must never contain a test seed of either block.
    ``split="test"`` is the one final evaluation and uses TEST_SEEDS only.
    ``split="test2"`` is the one supplementary evaluation and uses TEST2_SEEDS only.
    """
    seeds = set(int(s) for s in seeds)
    blocks = {"test": set(TEST_SEEDS), "test2": set(TEST2_SEEDS)}
    if split == "val":
        if seeds & (blocks["test"] | blocks["test2"]):
            raise ValueError("test seeds may only be used by the evaluation that owns their block")
    elif split in blocks:
        if not seeds <= blocks[split]:
            raise ValueError(f"split={split!r} must use its own test block only")
    else:
        raise ValueError(f"split must be 'val', 'test' or 'test2', got {split!r}")



def nominal(**overrides) -> EnvConfig:
    """The default cell: 2 kg panel, nominal pose ranges, no observation noise."""
    return replace(EnvConfig(), **overrides)


def randomized(**overrides) -> EnvConfig:
    """Panel mass between 1 and 3 kg and a noisy panel pose estimate. The offline data comes from here."""
    return replace(EnvConfig(panel_mass_range=(1.0, 3.0), obs_noise_pos=0.002, obs_noise_rot=0.005), **overrides)


def shifted(**overrides) -> EnvConfig:
    """Wider panel and target ranges, a heavier panel and more estimate noise than any training data saw."""
    cfg = EnvConfig(
        panel_xy_range=0.09,
        panel_yaw_range=0.5,
        target_yz_range=(0.12, 0.09),
        panel_mass_range=(3.0, 3.5),
        obs_noise_pos=0.004,
        obs_noise_rot=0.01,
    )
    return replace(cfg, **overrides)


CONDITIONS = {"nominal": nominal, "randomized": randomized, "shifted": shifted}



@dataclass(frozen=True)
class Scale:
    n_demos: int  # successful demonstrations to keep
    bc_steps: int  # gradient steps for every behaviour cloning run
    offline_episodes: tuple  # per offline source, in the order of 03_collect_offline.SOURCES
    iql_steps: int  # gradient steps for every IQL run
    eval_episodes: int  # test episodes per policy, training seed and condition
    val_episodes: int  # validation episodes per candidate in hyperparameter selection
    demo_counts: tuple  # smaller demo sets for the demo-count ablation, the first n demos in order


FULL = Scale(n_demos=50, bc_steps=20000, offline_episodes=(150, 150, 100, 200), iql_steps=50000,
             eval_episodes=100, val_episodes=50, demo_counts=(10, 20))
QUICK = Scale(n_demos=3, bc_steps=200, offline_episodes=(3, 3, 2, 4), iql_steps=200,
              eval_episodes=1, val_episodes=2, demo_counts=(1, 2))


def get_scale(quick: bool) -> Scale:
    return QUICK if quick else FULL


def first_episodes(episode_id, n: int) -> np.ndarray:
    """Boolean mask over steps that keeps the first ``n`` episodes, in the order they appear."""
    episode_id = np.asarray(episode_id)
    order = list(dict.fromkeys(episode_id.tolist()))
    return np.isin(episode_id, order[:n])



@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def media(self) -> Path:
        return self.root / "media"

    def show(self, path) -> str:
        """``path`` relative to the output root when it is inside it, for printing without a home folder."""
        path = Path(path)
        try:
            return str(path.resolve().relative_to(self.root.resolve()))
        except ValueError:
            return str(path)

    def make(self) -> "Paths":
        for p in (self.data, self.checkpoints, self.results, self.media):
            p.mkdir(parents=True, exist_ok=True)
        return self


def script_args(description: str, argv=None, extra=None):
    """Parse the options every script shares (``--quick``, ``--out-root``) plus any extra ones.

    Returns ``(args, scale, paths)``.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--quick", action="store_true", help="tiny run sizes for a smoke test")
    parser.add_argument("--out-root", default=str(REPO_ROOT), help="folder that holds data/, checkpoints/, results/, media/")
    if extra is not None:
        extra(parser)
    args = parser.parse_args(argv)
    return args, get_scale(args.quick), Paths(Path(args.out_root)).make()


def iql_run_config(steps: int, release_weight: float, seed: int = 0, **overrides):
    """The IQLConfig of the reported IQL runs. ``beta=0.0`` gives the matched behaviour cloning control."""
    from .iql import IQLConfig

    return replace(IQLConfig(steps=steps, release_weight=release_weight, multiscale=MULTISCALE, seed=seed,
                             **IQL_SETTINGS), **overrides)


def release_weight(paths: "Paths", use: bool = None) -> float:
    """The release weight for every BC and IQL model: held over release steps in the converted demos, or 1."""
    from .bc import release_weight_from_demos

    if not (USE_RELEASE_WEIGHT if use is None else use):
        return 1.0
    with np.load(paths.data / "demos_converted.npz", allow_pickle=False) as z:
        return release_weight_from_demos(z["obs"], z["actions"], cap=RELEASE_WEIGHT_CAP)
