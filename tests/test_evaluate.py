"""Seeds and conditions, the Wilson interval, aggregation, the writers, and the guard on test seeds."""

import csv
import math
import re
from pathlib import Path

import numpy as np
import pytest

from drywall import experiment as ex
from drywall.evaluate import aggregate, evaluate, wilson_interval, write_csv, write_failures, write_table
from drywall.env import EnvConfig

REPO = Path(__file__).resolve().parents[1]



def test_seed_ranges_never_overlap():
    groups = {
        "demo": set(ex.DEMO_SEEDS),
        "offline": set(ex.OFFLINE_SEEDS),
        "val": set(ex.VAL_SEEDS),
        "test": set(ex.TEST_SEEDS),
        "test2": set(ex.TEST2_SEEDS),
    }
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert groups[a].isdisjoint(groups[b]), (a, b)
    assert min(ex.DEMO_SEEDS) == 1000 and min(ex.OFFLINE_SEEDS) == 2000
    assert list(ex.VAL_SEEDS) == list(range(5000, 5050))
    assert list(ex.TEST_SEEDS) == list(range(9000, 9100))
    assert list(ex.TEST2_SEEDS) == list(range(9100, 9200))
    assert ex.TRAIN_SEEDS == (0, 1, 2)


def test_conditions_set_the_documented_values():
    assert ex.nominal() == EnvConfig()
    r = ex.randomized()
    assert r.panel_mass_range == (1.0, 3.0) and r.obs_noise_pos == 0.002 and r.obs_noise_rot == 0.005
    s = ex.shifted()
    assert s.panel_xy_range == 0.09 and s.panel_yaw_range == 0.5 and s.target_yz_range == (0.12, 0.09)
    assert s.panel_mass_range == (3.0, 3.5) and s.obs_noise_pos == 0.004 and s.obs_noise_rot == 0.01
    assert set(ex.CONDITIONS) == {"nominal", "randomized", "shifted"}
    assert ex.nominal(trace_hz=50).trace_hz == 50  # overrides pass through


def test_quick_scale_is_smaller_than_full_in_every_field():
    for name in ["n_demos", "bc_steps", "iql_steps", "eval_episodes", "val_episodes"]:
        assert getattr(ex.QUICK, name) < getattr(ex.FULL, name), name
    assert all(q < f for q, f in zip(ex.QUICK.offline_episodes, ex.FULL.offline_episodes))
    assert ex.FULL.n_demos == 50 and ex.FULL.eval_episodes == 100
    assert ex.get_scale(True) is ex.QUICK and ex.get_scale(False) is ex.FULL



def test_check_split_rejects_test_seeds_unless_asked_for_by_name():
    ex.check_split(list(ex.VAL_SEEDS)[:5], "val")
    ex.check_split(list(ex.TEST_SEEDS)[:5], "test")
    with pytest.raises(ValueError):
        ex.check_split([5000, 9000], "val")
    with pytest.raises(ValueError):
        ex.check_split([5000], "test")
    with pytest.raises(ValueError):
        ex.check_split([5000], "train")
    ex.check_split(list(ex.TEST2_SEEDS)[:5], "test2")
    for seeds, split in (([5000, 9100], "val"), ([9000], "test2"), ([9100], "test")):
        with pytest.raises(ValueError):
            ex.check_split(seeds, split)


def test_evaluate_refuses_test_seeds_by_default():
    class Still:
        def act(self, obs):
            return np.zeros(7, dtype=np.float32)

    with pytest.raises(ValueError):
        evaluate(Still(), EnvConfig(max_steps=2), [9000])
    out = evaluate(Still(), EnvConfig(max_steps=2), [5000, 5001])
    assert [s["seed"] for s in out] == [5000, 5001]


def test_only_the_evaluation_script_asks_for_the_test_split():
    scripts = sorted((REPO / "scripts").glob("0*.py"))
    assert len(scripts) == 7
    for path in scripts:
        source = path.read_text()
        uses_test = "TEST_SEEDS" in source or re.search(r'split\s*=\s*"test"', source)
        uses_test2 = "TEST2_SEEDS" in source or re.search(r'split\s*=\s*"test2"', source)
        assert bool(uses_test) == (path.name == "05_evaluate.py"), path.name
        assert bool(uses_test2) == (path.name == "07_supplementary.py"), path.name
    selection = (REPO / "scripts" / "04_train_iql.py").read_text()
    assert "VAL_SEEDS" in selection and 'split="val"' in selection



def test_wilson_interval_matches_a_known_value():
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-4)
    assert hi == pytest.approx(0.9433, abs=1e-4)


def test_wilson_interval_edge_cases():
    lo, hi = wilson_interval(0, 20)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0.1 < hi < 0.2
    lo, hi = wilson_interval(20, 20)
    assert hi == pytest.approx(1.0, abs=1e-12) and 0.8 < lo < 0.9
    lo, hi = wilson_interval(50, 100)
    assert lo + hi == pytest.approx(1.0)  # symmetric around one half
    assert wilson_interval(0, 0) == (0.0, 1.0)



def fake(seed, success, pos, rot, steps, failure, collision=False, force=False, peak=100.0,
         contact=True, speed=0.01, change=0.1):
    return {"seed": seed, "success": success, "pos_err": pos, "rot_err": rot, "steps": steps,
            "failure_type": failure, "collision": collision, "force_violation": force, "return": 1.0,
            "peak_wall_force": peak, "contact_at_release": contact if success else False,
            "release_speed": speed if success else None, "mean_action_change": change}


def test_aggregate_on_a_hand_made_list():
    s = [
        fake(0, True, 0.010, 0.02, 30, "success"),
        fake(1, True, 0.020, 0.04, 40, "success", collision=True),
        fake(2, False, 0.300, 0.50, 150, "no_grasp"),
        fake(3, False, 0.050, 0.10, 60, "dropped_at_wall", force=True),
    ]
    a = aggregate(s)
    assert a["episodes"] == 4 and a["successes"] == 2
    assert a["success_rate"] == 0.5
    assert (a["ci_low"], a["ci_high"]) == pytest.approx(wilson_interval(2, 4))
    assert a["pos_err_mean_success"] == pytest.approx(0.015)
    assert a["pos_err_median_success"] == pytest.approx(0.015)
    assert a["rot_err_mean_success"] == pytest.approx(0.03)
    assert a["pos_err_mean_all"] == pytest.approx(np.mean([0.01, 0.02, 0.3, 0.05]))
    assert a["pos_err_median_all"] == pytest.approx(0.035)
    assert a["rot_err_median_all"] == pytest.approx(0.07)
    assert a["collision_rate"] == 0.25 and a["force_violation_rate"] == 0.25
    assert a["steps_mean_success"] == 35
    assert a["failures"] == {"success": 2, "no_grasp": 1, "dropped_in_transit": 0, "dropped_at_wall": 1,
                             "timeout_holding": 0, "timeout_other": 0}


def test_aggregate_without_successes_gives_none_instead_of_nan():
    a = aggregate([fake(0, False, 0.3, 0.5, 150, "no_grasp")])
    assert a["success_rate"] == 0.0
    assert a["pos_err_mean_success"] is None and a["steps_mean_success"] is None



def results_fixture():
    good = [fake(i, i % 4 != 0, 0.01, 0.02, 30, "success" if i % 4 else "no_grasp") for i in range(8)]
    bad = [fake(i, False, 0.3, 0.5, 150, "timeout_holding") for i in range(8)]
    results = {("scripted", None, "nominal"): good}
    for seed in (0, 1):
        results[("bc", seed, "nominal")] = good
        results[("bc", seed, "shifted")] = bad
    return results


def test_csv_has_one_row_per_policy_seed_and_condition(tmp_path):
    path = write_csv(results_fixture(), tmp_path / "eval.csv")
    rows = list(csv.DictReader(open(path)))
    assert len(rows) == 5
    keys = {(r["policy"], r["train_seed"], r["condition"]) for r in rows}
    assert ("scripted", "", "nominal") in keys and ("bc", "1", "shifted") in keys
    shifted = [r for r in rows if r["condition"] == "shifted"][0]
    assert shifted["pos_err_mean_success"] == ""  # no successes: empty, never NaN
    assert "nan" not in path.read_text().lower()


def test_markdown_table_pools_over_training_seeds(tmp_path):
    path = write_table(results_fixture(), tmp_path / "table.md")
    text = path.read_text()
    lines = [l for l in text.splitlines() if l.startswith("| bc ")]
    assert len(lines) == 2  # one per condition, both training seeds pooled
    nominal = [l for l in lines if "nominal" in l][0]
    assert "12/16" in nominal  # 6 of 8 per seed, two seeds
    assert not re.search(r"\bnan\b", text, re.IGNORECASE)
    fpath = write_failures(results_fixture(), tmp_path / "failures.md")
    ftext = fpath.read_text()
    assert "timeout_holding" in ftext and "| bc | shifted |" in ftext



def test_first_episodes_keeps_the_first_n_in_order_of_appearance():
    from drywall.experiment import first_episodes

    episode_id = np.array([4, 4, 7, 7, 7, 2, 9, 9])
    np.testing.assert_array_equal(first_episodes(episode_id, 2), [1, 1, 1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(first_episodes(episode_id, 3), [1, 1, 1, 1, 1, 1, 0, 0])
    assert first_episodes(episode_id, 10).all()


def test_demo_counts_fit_inside_each_scale():
    assert ex.FULL.demo_counts == (10, 20)
    for scale in (ex.FULL, ex.QUICK):
        assert all(0 < n < scale.n_demos for n in scale.demo_counts)


def test_summary_json_pools_over_training_seeds():
    from drywall.evaluate import summary_table

    table = summary_table(results_fixture())
    bc = table["bc|nominal"]
    assert (bc["successes"], bc["episodes"]) == (12, 16)
    assert bc["success_rate"] == 0.75
    assert (bc["ci_low"], bc["ci_high"]) == pytest.approx(wilson_interval(12, 16))
    assert bc["pos_err_mean_success"] == pytest.approx(0.01) and bc["rot_err_mean_success"] == pytest.approx(0.02)
    assert bc["force_violation_rate"] == 0.0 and bc["collision_rate"] == 0.0
    assert table["bc|shifted"]["pos_err_mean_success"] is None
    assert set(table) == {"scripted|nominal", "bc|nominal", "bc|shifted"}


def test_weight_stats_from_known_advantages():
    import torch

    from drywall.evaluate import advantage_weight_stats

    class FakeCritics:
        def q_target(self, obs, act):
            return obs[:, 0]

        def value(self, obs):
            return torch.zeros(len(obs))

    obs = np.zeros((4, 29), dtype=np.float32)
    obs[:, 0] = [0.0, 0.1, 1.0, 5.0]  # advantages
    stats = advantage_weight_stats(FakeCritics(), obs, np.zeros((4, 7), np.float32), beta=3.0, clip=100.0)
    weights = np.minimum(np.exp(3.0 * obs[:, 0]), 100.0)
    assert stats["mean_adv"] == pytest.approx(1.525)
    assert stats["mean_weight"] == pytest.approx(weights.mean(), rel=1e-5)
    assert stats["frac_clipped"] == 0.25  # only exp(15) reaches the cap
    assert stats["frac_near_one"] == 0.5  # weights 1.0 and exp(0.3) = 1.35 are within 0.5 of one


def test_pick_best_breaks_ties_by_force_violations_then_smaller_beta():
    from drywall.evaluate import pick_best

    rows = [
        dict(expectile=0.7, beta=10.0, successes=30, force_violation_rate=0.1),
        dict(expectile=0.9, beta=3.0, successes=30, force_violation_rate=0.1),
        dict(expectile=0.7, beta=1.0, successes=30, force_violation_rate=0.2),
        dict(expectile=0.9, beta=1.0, successes=12, force_violation_rate=0.0),
    ]
    assert pick_best(rows) == rows[1]
    rows[1]["force_violation_rate"] = 0.15
    assert pick_best(rows) == rows[0]
    rows[3]["successes"] = 31
    assert pick_best(rows) == rows[3]



def test_clean_success_needs_no_force_violation_and_no_collision():
    s = [
        fake(0, True, 0.01, 0.02, 30, "success", peak=100.0),
        fake(1, True, 0.01, 0.02, 30, "success", force=True, peak=400.0),
        fake(2, True, 0.01, 0.02, 30, "success", collision=True, peak=200.0),
        fake(3, True, 0.01, 0.02, 30, "success", peak=300.0),
        fake(4, False, 0.3, 0.5, 150, "no_grasp", force=True, peak=900.0),
    ]
    a = aggregate(s)
    assert a["clean_successes"] == 2 and a["clean_success_rate"] == 0.4
    assert (a["clean_ci_low"], a["clean_ci_high"]) == pytest.approx(wilson_interval(2, 5))
    assert a["peak_force_median_success"] == pytest.approx(250.0)  # successes only: 100, 200, 300, 400
    assert a["peak_force_p90_success"] == pytest.approx(np.percentile([100, 200, 300, 400], 90))
    empty = aggregate([fake(0, False, 0.3, 0.5, 150, "no_grasp")])
    assert empty["clean_successes"] == 0 and empty["peak_force_median_success"] is None


def test_clean_success_reaches_every_output(tmp_path):
    from drywall.evaluate import summary_table

    results = results_fixture()
    row = summary_table(results)["bc|nominal"]
    for key in ("clean_successes", "clean_success_rate", "clean_ci_low", "clean_ci_high",
                "peak_force_median_success", "peak_force_p90_success"):
        assert key in row, key
    header = open(write_csv(results, tmp_path / "e.csv")).readline()
    assert "clean_success_rate" in header and "peak_force_p90_success" in header
    assert "clean success" in write_table(results, tmp_path / "t.md").read_text()


def test_results_round_trip_through_the_recorded_episode_file(tmp_path):
    from drywall.evaluate import load_recorded, save_recorded

    results = results_fixture()
    path = save_recorded(results, tmp_path / "eval_episodes.json")
    back = load_recorded(path)
    assert list(back) == list(results)  # same keys, same order, None kept for the scripted seed
    assert all(back[k] == results[k] for k in results)


def test_wilson_bounds_are_exact_at_zero_and_all_successes():
    for n in (1, 2, 3, 7, 50, 100, 300):
        assert wilson_interval(0, n)[0] == 0.0
        assert wilson_interval(n, n)[1] == 1.0
        lo, hi = wilson_interval(0, n)
        assert lo <= 0.0 <= hi



def test_release_speed_limit_is_a_small_positive_number():
    assert isinstance(ex.RELEASE_SPEED_LIMIT, float) and 0.0 < ex.RELEASE_SPEED_LIMIT <= 0.1


def test_strict_success_needs_contact_a_slow_release_and_a_clean_episode():
    from drywall.evaluate import strict_success

    limit = ex.RELEASE_SPEED_LIMIT
    ok = fake(0, True, 0.01, 0.02, 30, "success", speed=0.5 * limit)
    assert strict_success(ok)
    assert not strict_success({**ok, "contact_at_release": False})
    assert not strict_success({**ok, "release_speed": 2 * limit})
    assert not strict_success({**ok, "release_speed": limit})  # exactly at the limit fails, it has to be below
    assert not strict_success({**ok, "force_violation": True})
    assert not strict_success({**ok, "collision": True})
    assert not strict_success(fake(1, False, 0.3, 0.5, 150, "no_grasp"))


def test_aggregate_reports_strict_success_and_the_release_statistics():
    limit = ex.RELEASE_SPEED_LIMIT
    s = [
        fake(0, True, 0.01, 0.02, 30, "success", speed=0.1 * limit, change=0.1),
        fake(1, True, 0.01, 0.02, 30, "success", speed=0.3 * limit, contact=False, change=0.3),
        fake(2, True, 0.01, 0.02, 30, "success", speed=3.0 * limit, change=0.2),
        fake(3, True, 0.01, 0.02, 30, "success", speed=0.2 * limit, force=True, change=0.2),
        fake(4, False, 0.3, 0.5, 150, "no_grasp", change=None),
    ]
    a = aggregate(s)
    assert a["strict_successes"] == 1 and a["strict_success_rate"] == 0.2
    assert (a["strict_ci_low"], a["strict_ci_high"]) == pytest.approx(wilson_interval(1, 5))
    assert a["no_contact_share_success"] == 0.25
    assert a["release_speed_median_success"] == pytest.approx(0.25 * limit)  # median of 0.1, 0.2, 0.3, 3.0
    assert a["mean_action_change"] == pytest.approx(0.2)  # episodes without a value are left out
    empty = aggregate([fake(0, False, 0.3, 0.5, 150, "no_grasp", change=None)])
    assert empty["strict_successes"] == 0 and empty["no_contact_share_success"] is None
    assert empty["release_speed_median_success"] is None and empty["mean_action_change"] is None


def test_strict_success_reaches_every_output(tmp_path):
    from drywall.evaluate import summary_table

    results = results_fixture()
    row = summary_table(results)["bc|nominal"]
    for key in ("strict_successes", "strict_success_rate", "strict_ci_low", "strict_ci_high",
                "no_contact_share_success", "release_speed_median_success", "mean_action_change"):
        assert key in row, key
    header = open(write_csv(results, tmp_path / "e.csv")).readline()
    for key in ("strict_success_rate", "no_contact_share_success", "release_speed_median_success",
                "mean_action_change"):
        assert key in header, key
    text = write_table(results, tmp_path / "t.md").read_text()
    assert "strict success" in text and "no contact at release" in text and "release speed" in text


def test_table_keeps_the_success_and_clean_columns_first():
    """The first seven columns stay where they were, so older tables can be compared column by column."""
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        header = write_table(results_fixture(), Path(d) / "t.md").read_text().splitlines()[0]
    cols = [c.strip() for c in header.strip("|").split("|")]
    assert cols[:7] == ["policy", "condition", "success", "rate (95% Wilson)", "per seed", "clean success",
                        "clean rate (95% Wilson)"]


def test_scripted_controller_succeeds_strictly_on_a_development_seed():
    from drywall.evaluate import strict_success
    from drywall.scripted import ScriptedConfig, ScriptedPolicy

    cfg = ex.nominal()
    s = evaluate(ScriptedPolicy(ScriptedConfig(), cfg), cfg, [7])[0]
    assert s["success"] and strict_success(s)



class _Still:
    def act(self, obs):
        return np.array([0.3, 0.0, -0.2, 0.0, 0.0, 0.1, -1.0], dtype=np.float32)


def _tiny_conditions():
    return {"tiny": lambda: EnvConfig(max_steps=6)}


def _recorded_without_new_fields():
    from drywall.evaluate import NEW_FIELDS

    results = {("still", 0, "tiny"): evaluate(_Still(), EnvConfig(max_steps=6), [5000, 5001])}
    return {k: [{f: v for f, v in s.items() if f not in NEW_FIELDS} for s in rows] for k, rows in results.items()}


def test_replay_adds_the_new_fields_and_keeps_everything_else():
    from drywall.evaluate import NEW_FIELDS, replay_recorded

    recorded = _recorded_without_new_fields()
    out = replay_recorded(recorded, lambda name, k, c: _Still(), split="val", conditions=_tiny_conditions())
    assert list(out) == list(recorded)
    for old, new in zip(recorded[("still", 0, "tiny")], out[("still", 0, "tiny")]):
        assert {f: new[f] for f in old} == old
        assert set(new) == set(old) | set(NEW_FIELDS)


def test_replay_refuses_a_record_it_cannot_reproduce():
    from drywall.evaluate import ReplayMismatch, replay_recorded

    for field, value in (("steps", 5), ("success", True), ("failure_type", "timeout_other"), ("pos_err", 0.123)):
        recorded = _recorded_without_new_fields()
        recorded[("still", 0, "tiny")][1][field] = value
        with pytest.raises(ReplayMismatch, match=field):
            replay_recorded(recorded, lambda name, k, c: _Still(), split="val", conditions=_tiny_conditions())


def test_replay_keeps_the_seed_guard():
    from drywall.evaluate import replay_recorded

    recorded = _recorded_without_new_fields()
    with pytest.raises(ValueError):
        replay_recorded(recorded, lambda name, k, c: _Still(), split="test", conditions=_tiny_conditions())
