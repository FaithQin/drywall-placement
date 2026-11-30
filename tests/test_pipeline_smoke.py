"""The whole pipeline at quick scale in a temporary folder. It checks artifacts, never performance."""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from drywall.data import TransitionDataset

REPO = Path(__file__).resolve().parents[1]
POLICIES = ["scripted", "bc_n1", "bc_n2", "bc", "iql", "bc_offline", "bc_iql"]  # quick demo counts are 1 and 2
CONDITIONS = ["nominal", "randomized", "shifted"]


@pytest.fixture(scope="module")
def out_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    env = {**os.environ, "PYTHON": sys.executable}
    start = time.time()
    run = subprocess.run(["bash", str(REPO / "scripts" / "run_all.sh"), "--quick", "--out-root", str(root)],
                         cwd=REPO, env=env, capture_output=True, text=True)
    print(run.stdout[-4000:], run.stderr[-4000:])
    assert run.returncode == 0, run.stderr[-4000:]
    (root / "run_all_stdout.txt").write_text(run.stdout)
    for script, mode in (("02_train_bc.py", ["--select"]), ("04_train_iql.py", ["--diagnose", "1.0,0.1"]),
                         ("04_train_iql.py", ["--select"])):
        extra = subprocess.run([sys.executable, str(REPO / "scripts" / script), "--quick", *mode,
                                "--out-root", str(root)], cwd=REPO, capture_output=True, text=True)
        assert extra.returncode == 0, extra.stderr[-4000:]
    print(f"smoke pipeline wall time {time.time() - start:.1f} s")
    return root


EXPECTED = [
    "data/demos_raw.npz", "data/demos_converted.npz", "data/demos_relabelled.npz", "data/offline.npz",
    "results/demo_conversion.json", "results/offline_composition.md", "results/iql_selection.md",
    "results/eval.csv", "results/table.md", "results/failures.md", "results/eval_episodes.json",
    "results/summary.json", "results/iql_reward_scale.md", "results/iql_selection.json", "results/bc_selection.md",
    "results/clean_success_rates.png", "results/supplementary.md", "results/supplementary_episodes.json",
    "results/shift_factors.md", "results/shift_factors_episodes.json",
    "results/success_rates.png", "results/training_curves.png", "results/strict_success_rates.png",
    "results/matched_control.md", "results/matched_control_episodes.json",
    "media/bc_rollout.gif", "media/iql_rollout.gif", "media/learned_failure.gif",
]


def test_every_artifact_exists(out_root):
    for rel in EXPECTED:
        assert (out_root / rel).is_file() and (out_root / rel).stat().st_size > 0, rel
    for k in (0, 1, 2):
        assert (out_root / f"checkpoints/bc_seed{k}.pt").is_file()
        assert (out_root / f"results/bc_history_seed{k}.json").is_file()
        for name in ("bc_n1", "bc_n2", "iql", "bc_offline", "bc_iql", "bc_offline_success", "bc_matched"):
            assert (out_root / f"checkpoints/{name}_seed{k}.pt").is_file(), (name, k)
            assert (out_root / f"results/{name}_history_seed{k}.json").is_file(), (name, k)


def test_datasets_pass_validation(out_root):
    for rel in ("data/offline.npz", "data/demos_relabelled.npz"):
        ds = TransitionDataset.load(out_root / rel)
        ds.validate()
        assert len(ds) > 0
    offline = TransitionDataset.load(out_root / "data/offline.npz")
    assert len(offline.meta["sources"]) == 4


def test_table_has_every_policy_and_condition(out_root):
    text = (out_root / "results/table.md").read_text()
    for p in POLICIES:
        for c in CONDITIONS:
            assert re.search(rf"^\| {p} \| {c} \|", text, re.MULTILINE), (p, c)


def test_no_file_contains_nan(out_root):
    for path in out_root.rglob("*"):
        if path.suffix in (".md", ".csv", ".json"):
            assert not re.search(r"\bnan\b", path.read_text(), re.IGNORECASE), path
            if path.suffix == ".json":
                json.loads(path.read_text())  # strict enough: NaN would have been caught above
        elif path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as z:
                for key in z.files:
                    arr = z[key]
                    if arr.dtype.kind == "f":
                        assert np.all(np.isfinite(arr)), (path, key)


def test_summary_json_has_every_policy_and_condition(out_root):
    summary = json.loads((out_root / "results/summary.json").read_text())
    for p in POLICIES:
        for c in CONDITIONS:
            row = summary[f"{p}|{c}"]
            assert row["episodes"] > 0 and 0.0 <= row["ci_low"] <= row["success_rate"] <= row["ci_high"] <= 1.0
    assert "Selection on validation seeds" in (out_root / "results/iql_selection.md").read_text()
    assert "Reward scale diagnostic" in (out_root / "results/iql_selection.md").read_text()


def test_tables_rebuild_identically_from_the_recorded_episodes(out_root):
    before = {name: (out_root / "results" / name).read_text() for name in ("table.md", "eval.csv", "summary.json")}
    run = subprocess.run([sys.executable, str(REPO / "scripts" / "05_evaluate.py"), "--quick", "--from-recorded",
                          "--out-root", str(out_root)], cwd=REPO, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-4000:]
    assert "no episode run" in run.stdout
    for name, text in before.items():
        assert (out_root / "results" / name).read_text() == text, name


def test_supplementary_tables_cover_their_policies(out_root):
    supp = (out_root / "results/supplementary.md").read_text()
    assert supp.splitlines()[0].startswith("Second held-out block") and "run once" in supp.splitlines()[0]
    for p in ("bc", "bc_offline_success", "iql", "bc_iql"):
        for c in CONDITIONS:
            assert re.search(rf"^\| {p} \| {c} \|", supp, re.MULTILINE), (p, c)
    factors = (out_root / "results/shift_factors.md").read_text()
    assert factors.startswith("Validation seeds")
    for p in ("scripted", "bc", "iql", "bc_iql"):
        for f in ("heavy panel", "noisy estimates", "wide poses"):
            assert re.search(rf"^\| {p} \| {f} \|", factors, re.MULTILINE), (p, f)


def test_printed_paths_are_relative_to_the_output_root(out_root):
    printed = (out_root / "run_all_stdout.txt").read_text()
    assert "wrote" in printed
    assert str(out_root) not in printed and str(REPO) not in printed and str(Path.home()) not in printed


def test_matched_control_covers_its_policies_on_validation_seeds(out_root):
    text = (out_root / "results/matched_control.md").read_text()
    first = text.splitlines()[0]
    assert first.startswith("Validation seeds") and "chosen on the randomized validation seeds" in first
    assert "training seed 0" in first and "optimistic" in first
    assert "strict success" in text
    for p in ("bc_matched", "iql", "bc_offline"):
        for c in CONDITIONS:
            assert re.search(rf"^\| {p} \| {c} \|", text, re.MULTILINE), (p, c)
    episodes = json.loads((out_root / "results/matched_control_episodes.json").read_text())
    seeds = {s["seed"] for rows in episodes.values() for s in rows}
    assert seeds and all(5000 <= s < 5050 for s in seeds)


def test_replay_reproduces_every_recorded_episode_and_keeps_the_tables(out_root):
    """--replay reruns the recorded episodes, adds the release fields and leaves every success count as it was."""
    for script, name, table in (("05_evaluate.py", "eval_episodes.json", "table.md"),
                                ("07_supplementary.py", "supplementary_episodes.json", "supplementary.md")):
        path = out_root / "results" / name
        before = json.loads(path.read_text())
        stripped = {k: [{f: v for f, v in s.items()
                         if f not in ("contact_at_release", "release_speed", "mean_action_change")} for s in rows]
                    for k, rows in before.items()}
        path.write_text(json.dumps(stripped) + "\n")
        old_table = (out_root / "results" / table).read_text()
        run = subprocess.run([sys.executable, str(REPO / "scripts" / script), "--quick", "--replay",
                              "--out-root", str(out_root)], cwd=REPO, capture_output=True, text=True)
        assert run.returncode == 0, run.stderr[-4000:]
        assert "matched its record" in run.stdout
        assert json.loads(path.read_text()) == before, script
        assert (out_root / "results" / table).read_text() == old_table, script


FINAL_POLICIES = ("bc_final", "bc", "bc_offline_success_final", "bc_offline_success", "iql")


def checkpoint_bytes(root: Path) -> dict:
    return {p.name: p.read_bytes() for p in (root / "checkpoints").glob("*.pt")}


@pytest.fixture(scope="module")
def bc_final_runs(out_root):
    """--bc-final run twice, the second time to see that it keeps the checkpoints the first one wrote."""
    before, runs = checkpoint_bytes(out_root), []
    for _ in range(2):
        run = subprocess.run([sys.executable, str(REPO / "scripts" / "07_supplementary.py"), "--quick", "--bc-final",
                              "--out-root", str(out_root)], cwd=REPO, capture_output=True, text=True)
        assert run.returncode == 0, run.stderr[-4000:]
        runs.append((run.stdout, checkpoint_bytes(out_root)))
    return before, runs


def test_bc_final_adds_checkpoints_and_never_overwrites_one(bc_final_runs):
    before, ((_, after_first), (second_out, after_second)) = bc_final_runs
    new = {f"{name}_final_seed{k}.pt" for name in ("bc", "bc_offline_success") for k in (0, 1, 2)}
    assert not new & set(before) and set(after_first) == set(before) | new
    assert all(after_first[name] == data for name, data in before.items())
    assert after_second == after_first and "kept" in second_out


def test_bc_final_compares_final_and_best_weights_on_the_same_validation_episodes(bc_final_runs, out_root):
    for name in ("bc_final", "bc_offline_success_final"):
        for k in (0, 1, 2):
            h = json.loads((out_root / f"results/{name}_history_seed{k}.json").read_text())
            assert h["select_best"] is False
            assert len(h["val_motion_se"]) == len(h["val_suction_ce"]) == len(h["step"]) > 0
    text = (out_root / "results/bc_final_weights.md").read_text()
    first = text.splitlines()[0]
    assert first.startswith("Validation seeds") and "test block" in first
    assert "iql settings were chosen on the randomized validation seeds" in first
    assert "BC variant" in first and "nominal validation seeds" in first
    assert "clean success" in text and "strict success" in text and "dropped_at_wall" in text
    for p in FINAL_POLICIES:
        for c in CONDITIONS:
            assert re.search(rf"^\| {p} \| {c} \|", text, re.MULTILINE), (p, c)
    for k in (0, 1, 2):  # best step and both loss parts at the best and the last step, retraced from the reported run
        assert re.search(rf"^\| bc \| {k} \| \d+ \|( \d+\.\d+ \|){{4}} yes \|$", text, re.MULTILINE), k
        assert re.search(rf"^\| bc_offline_success \| {k} \| \d+ \|( \d+\.\d+ \|){{4}} yes \|$", text, re.MULTILINE), k
    episodes = json.loads((out_root / "results/bc_final_weights_episodes.json").read_text())
    assert len(episodes) == len(FINAL_POLICIES) * 3 * len(CONDITIONS)
    assert len({tuple(s["seed"] for s in rows) for rows in episodes.values()}) == 1  # identical episodes in every row
    assert all(5000 <= s["seed"] < 5050 for rows in episodes.values() for s in rows)
