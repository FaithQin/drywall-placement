"""Evaluating policies on fixed seeds, summarising the episodes, and writing the result tables.

Results are passed around as a dict that maps ``(policy, train_seed,
condition)`` to a list of episode summaries from ``rollout``. The scripted
reference has no training seed and uses ``None``. A statistic that is not
defined, such as the mean error over successes when there were none, is
``None`` and is written as an empty cell, so no file ever holds a NaN.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from .env import DrywallEnv
from .experiment import CONDITIONS, RELEASE_SPEED_LIMIT, check_split
from .rollout import FAILURE_TYPES, run_policy_episode

Z95 = 1.959963984540054  # two-sided 95 percent point of the standard normal


def evaluate(policy, env_cfg, seeds, split: str = "val") -> list:
    """Run one episode per seed and return the summaries. Test seeds need ``split="test"``."""
    seeds = [int(s) for s in seeds]
    check_split(seeds, split)
    env = DrywallEnv(env_cfg)
    out = [run_policy_episode(env, policy, s).summary for s in seeds]
    env.close()
    return out


def wilson_interval(k: int, n: int, z: float = Z95):
    """Wilson score interval for k successes out of n trials. Returns (low, high)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # At 0 or n successes one bound is exactly 0 or 1. Computed, it can land a rounding error past the rate.
    low = 0.0 if k == 0 else max(0.0, centre - half)
    high = 1.0 if k == n else min(1.0, centre + half)
    return low, high


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def _median(values):
    return float(np.median(values)) if len(values) else None


def strict_success(s: dict, speed_limit: float = RELEASE_SPEED_LIMIT) -> bool:
    """A clean success whose panel was touching the wall and moving slower than ``speed_limit`` when let go.

    The environment's success rule checks only the pose at release, so a panel
    let go short of the wall, or still moving, can land inside the tolerance and
    still count as placed. Strict success adds the contact and speed checks.
    """
    return bool(s["success"] and not s["force_violation"] and not s["collision"]
                and s["contact_at_release"] and s["release_speed"] < speed_limit)


def aggregate(summaries) -> dict:
    """Success rate with its Wilson interval, errors, safety rates, steps and failure counts."""
    n = len(summaries)
    wins = [s for s in summaries if s["success"]]
    lo, hi = wilson_interval(len(wins), n)
    out = {
        "episodes": n,
        "successes": len(wins),
        "success_rate": len(wins) / n if n else 0.0,
        "ci_low": lo,
        "ci_high": hi,
    }
    for key in ("pos_err", "rot_err"):
        out[f"{key}_mean_success"] = _mean([s[key] for s in wins])
        out[f"{key}_median_success"] = _median([s[key] for s in wins])
        out[f"{key}_mean_all"] = _mean([s[key] for s in summaries])
        out[f"{key}_median_all"] = _median([s[key] for s in summaries])
    out["collision_rate"] = _mean([float(s["collision"]) for s in summaries]) or 0.0
    out["force_violation_rate"] = _mean([float(s["force_violation"]) for s in summaries]) or 0.0
    out["steps_mean_success"] = _mean([s["steps"] for s in wins])
    # A clean success also never broke the force limit and never collided on the way.
    clean = [s for s in wins if not s["force_violation"] and not s["collision"]]
    c_lo, c_hi = wilson_interval(len(clean), n)
    out["clean_successes"] = len(clean)
    out["clean_success_rate"] = len(clean) / n if n else 0.0
    out["clean_ci_low"], out["clean_ci_high"] = c_lo, c_hi
    strict = [s for s in wins if strict_success(s)]
    s_lo, s_hi = wilson_interval(len(strict), n)
    out["strict_successes"] = len(strict)
    out["strict_success_rate"] = len(strict) / n if n else 0.0
    out["strict_ci_low"], out["strict_ci_high"] = s_lo, s_hi
    out["no_contact_share_success"] = _mean([float(not s["contact_at_release"]) for s in wins])
    out["release_speed_median_success"] = _median([s["release_speed"] for s in wins])
    out["mean_action_change"] = _mean([s["mean_action_change"] for s in summaries if s["mean_action_change"] is not None])
    peaks = [s["peak_wall_force"] for s in wins]
    out["peak_force_median_success"] = _median(peaks)
    out["peak_force_p90_success"] = float(np.percentile(peaks, 90)) if peaks else None
    out["failures"] = {t: sum(s["failure_type"] == t for s in summaries) for t in FAILURE_TYPES}
    return out


CSV_FIELDS = [
    "episodes", "successes", "success_rate", "ci_low", "ci_high",
    "pos_err_mean_success", "pos_err_median_success", "pos_err_mean_all", "pos_err_median_all",
    "rot_err_mean_success", "rot_err_median_success", "rot_err_mean_all", "rot_err_median_all",
    "collision_rate", "force_violation_rate", "steps_mean_success",
    "clean_successes", "clean_success_rate", "clean_ci_low", "clean_ci_high",
    "peak_force_median_success", "peak_force_p90_success",
    "strict_successes", "strict_success_rate", "strict_ci_low", "strict_ci_high",
    "no_contact_share_success", "release_speed_median_success", "mean_action_change",
]


def _cell(x):
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.6g}"
    return x


def write_csv(results: dict, path) -> Path:
    """One row per policy, training seed and condition."""
    path = Path(path)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["policy", "train_seed", "condition", *CSV_FIELDS, *(f"n_{t}" for t in FAILURE_TYPES)])
        for (policy, seed, condition), summaries in results.items():
            a = aggregate(summaries)
            writer.writerow([policy, "" if seed is None else seed, condition, *(_cell(a[k]) for k in CSV_FIELDS),
                             *(a["failures"][t] for t in FAILURE_TYPES)])
    return path


def pooled(results: dict) -> dict:
    """Group the results by (policy, condition), keeping each training seed's list apart."""
    groups = {}
    for (policy, seed, condition), summaries in results.items():
        groups.setdefault((policy, condition), []).append((seed, summaries))
    return groups


def _fmt(x, scale=1.0, digits=1):
    return "n/a" if x is None else f"{x * scale:.{digits}f}"


STRICT_HEADER = ("strict success | strict rate (95% Wilson) | no contact at release (share of succ) | "
                 "release speed mm/s (succ, median) | action change (mean) | ")
STRICT_RULE = "--- | --- | --- | --- | --- | "


def strict_cells(a: dict) -> str:
    """The cells under ``STRICT_HEADER``, each followed by its separator."""
    return (f"{a['strict_successes']}/{a['episodes']} | "
            f"{a['strict_success_rate']:.2f} ({a['strict_ci_low']:.2f} to {a['strict_ci_high']:.2f}) | "
            f"{_fmt(a['no_contact_share_success'], 1, 2)} | {_fmt(a['release_speed_median_success'], 1000)} | "
            f"{_fmt(a['mean_action_change'], 1, 3)} | ")


def write_table(results: dict, path) -> Path:
    """Markdown table with the episodes of all training seeds pooled, plus each seed's own rate."""
    lines = [
        "| policy | condition | success | rate (95% Wilson) | per seed | clean success | clean rate (95% Wilson) | "
        + STRICT_HEADER +
        "pos err mm (succ, mean) | rot err deg (succ, mean) | collision | force viol. | peak force N (succ, median / p90) | "
        "steps (succ) |",
        "| --- | --- | --- | --- | --- | --- | --- | " + STRICT_RULE + "--- | --- | --- | --- | --- | --- |",
    ]
    for (policy, condition), parts in pooled(results).items():
        everything = [s for _, summaries in parts for s in summaries]
        a = aggregate(everything)
        per_seed = " / ".join(f"{aggregate(s)['success_rate']:.2f}" for _, s in parts) if len(parts) > 1 else "-"
        lines.append(
            f"| {policy} | {condition} | {a['successes']}/{a['episodes']} | "
            f"{a['success_rate']:.2f} ({a['ci_low']:.2f} to {a['ci_high']:.2f}) | {per_seed} | "
            f"{a['clean_successes']}/{a['episodes']} | "
            f"{a['clean_success_rate']:.2f} ({a['clean_ci_low']:.2f} to {a['clean_ci_high']:.2f}) | "
            f"{strict_cells(a)}"
            f"{_fmt(a['pos_err_mean_success'], 1000)} | {_fmt(a['rot_err_mean_success'], 180 / math.pi, 2)} | "
            f"{a['collision_rate']:.2f} | {a['force_violation_rate']:.2f} | "
            f"{_fmt(a['peak_force_median_success'], 1, 0)} / {_fmt(a['peak_force_p90_success'], 1, 0)} | "
            f"{_fmt(a['steps_mean_success'])} |"
        )
    path = Path(path)
    path.write_text("\n".join(lines) + "\n")
    return path


def write_failures(results: dict, path) -> Path:
    """Markdown table of failure type counts per policy and condition, training seeds pooled."""
    lines = ["| policy | condition | episodes | " + " | ".join(FAILURE_TYPES) + " |",
             "| --- | --- | --- | " + " | ".join("---" for _ in FAILURE_TYPES) + " |"]
    for (policy, condition), parts in pooled(results).items():
        a = aggregate([s for _, summaries in parts for s in summaries])
        counts = " | ".join(str(a["failures"][t]) for t in FAILURE_TYPES)
        lines.append(f"| {policy} | {condition} | {a['episodes']} | {counts} |")
    path = Path(path)
    path.write_text("\n".join(lines) + "\n")
    return path


SUMMARY_FIELDS = ["successes", "episodes", "success_rate", "ci_low", "ci_high", "force_violation_rate",
                  "collision_rate", "pos_err_mean_success", "rot_err_mean_success",
                  "clean_successes", "clean_success_rate", "clean_ci_low", "clean_ci_high",
                  "peak_force_median_success", "peak_force_p90_success",
                  "strict_successes", "strict_success_rate", "strict_ci_low", "strict_ci_high",
                  "no_contact_share_success", "release_speed_median_success", "mean_action_change"]


def summary_table(results: dict) -> dict:
    """Pooled numbers per ``"policy|condition"``, the content of results/summary.json."""
    out = {}
    for (policy, condition), parts in pooled(results).items():
        a = aggregate([s for _, summaries in parts for s in summaries])
        out[f"{policy}|{condition}"] = {k: a[k] for k in SUMMARY_FIELDS}
    return out


def advantage_weight_stats(critics, obs, actions, beta: float, clip: float) -> dict:
    """Advantages and policy weights exp(beta * (Q - V)) of trained critics on a set of transitions.

    ``frac_clipped`` is the share of weights at the cap and ``frac_near_one`` the
    share within 0.5 of one, which is what every weight looks like when the
    advantages are too small to tell actions apart.
    """
    import torch

    with torch.no_grad():
        o, a = torch.as_tensor(np.asarray(obs)), torch.as_tensor(np.asarray(actions))
        adv = (critics.q_target(o, a) - critics.value(o)).numpy()
    raw = np.exp(np.minimum(beta * adv, 50.0))
    weights = np.minimum(raw, clip)
    return {
        "mean_adv": float(np.mean(adv)),
        "mean_weight": float(np.mean(weights)),
        "frac_clipped": float(np.mean(raw >= clip)),
        "frac_near_one": float(np.mean(np.abs(weights - 1.0) <= 0.5)),
    }


def pick_best(rows: list) -> dict:
    """Most validation successes, then fewer force violations, then the smaller beta."""
    return min(rows, key=lambda r: (-r["successes"], r["force_violation_rate"], r["beta"]))


def episode_key(policy: str, seed, condition: str) -> str:
    return f"{policy}|{'' if seed is None else seed}|{condition}"


def save_recorded(results: dict, path) -> Path:
    """Write every episode summary, keyed ``policy|train_seed|condition``, so tables can be rebuilt later."""
    path = Path(path)
    path.write_text(json.dumps({episode_key(*key): summaries for key, summaries in results.items()}) + "\n")
    return path


def load_recorded(path) -> dict:
    """Read a file written by ``save_recorded`` back into the results dict, in the same order."""
    out = {}
    for key, summaries in json.loads(Path(path).read_text()).items():
        policy, seed, condition = key.split("|")
        out[(policy, None if seed == "" else int(seed), condition)] = summaries
    return out


REPLAY_CHECKED = ("success", "steps", "pos_err", "failure_type")  # must equal the record exactly
NEW_FIELDS = ("contact_at_release", "release_speed", "mean_action_change")  # taken from the replay


class ReplayMismatch(RuntimeError):
    """A replayed episode did not reproduce its recorded outcome."""


def replay_recorded(recorded: dict, load_policy, split: str, conditions: dict = CONDITIONS) -> dict:
    """Run every recorded episode again and return the records with ``NEW_FIELDS`` filled in.

    ``load_policy(name, train_seed, condition)`` gives the policy that made a
    record. Each episode is rerun on its own seed and condition, and every
    field in ``REPLAY_CHECKED`` must equal the record exactly. If any does not,
    ``ReplayMismatch`` names every such episode and nothing is returned, so a
    caller that writes only on return changes nothing. The seed guard of
    ``evaluate`` applies as usual through ``split``.
    """
    out, mismatches = {}, []
    for (name, k, condition), records in recorded.items():
        seeds = [r["seed"] for r in records]
        fresh = evaluate(load_policy(name, k, condition), conditions[condition](), seeds, split=split)
        rows = []
        for rec, s in zip(records, fresh):
            bad = [f"{f} {rec[f]!r} != {s[f]!r}" for f in REPLAY_CHECKED if rec[f] != s[f]]
            if bad:
                mismatches.append(f"{episode_key(name, k, condition)} episode seed {rec['seed']}: " + ", ".join(bad))
            rows.append({**{f: v for f, v in rec.items() if f not in NEW_FIELDS}, **{f: s[f] for f in NEW_FIELDS}})
        out[(name, k, condition)] = rows
    if mismatches:
        raise ReplayMismatch(f"{len(mismatches)} replayed episodes differ from their records:\n" + "\n".join(mismatches))
    return out
