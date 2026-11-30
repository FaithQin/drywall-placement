"""The MuJoCo scene: the parts of the cell, their sizes, and how the model is loaded."""

import mujoco
import numpy as np
import pytest

from drywall import scene


@pytest.fixture(scope="module")
def model():
    return scene.load_model()


@pytest.fixture()
def data(model):
    d = mujoco.MjData(model)
    scene.reset_to_home(model, d)
    return d


def test_arm_has_six_position_controlled_joints(model):
    assert model.nu == 6
    assert scene.ARM_JOINTS == ("j1", "j2", "j3", "j4", "j5", "j6")
    for name in scene.ARM_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert jid >= 0
        assert model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE


def test_panel_matches_the_suggested_size_and_mass(model):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "panel_geom")
    np.testing.assert_allclose(2 * model.geom_size[gid], [0.6, 0.4, 0.010])
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "panel")
    assert model.body_mass[bid] == pytest.approx(2.0)
    assert 1.0 <= model.body_mass[bid] <= 3.0


def test_wall_is_vertical_and_faces_the_robot(model, data):
    geo = scene.geometry(model, data)
    assert geo.wall_x == pytest.approx(0.75)
    # Outward normal of the wall points back toward the robot base.
    np.testing.assert_allclose(geo.wall_normal, [-1.0, 0.0, 0.0])


def test_target_marker_is_movable_and_does_not_collide(model):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target")
    assert model.body_mocapid[bid] >= 0
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_geom")
    assert model.geom_contype[gid] == 0 and model.geom_conaffinity[gid] == 0


def test_suction_and_fixture_welds_exist_and_start_released(model, data):
    for name in ("suction", "fixture"):
        eid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, name)
        assert eid >= 0
        assert model.eq_type[eid] == mujoco.mjtEq.mjEQ_WELD
        assert data.eq_active[eid] == 0


def test_home_pose_holds_the_tool_pointing_down_above_the_rack(model, data):
    geo = scene.geometry(model, data)
    T_tool = scene.site_pose(model, data, "tool")
    tool_axis = T_tool[:3, 2]
    assert tool_axis[2] < -0.99
    assert T_tool[2, 3] > geo.rack_top_z + 0.10
    T_panel = scene.body_pose(model, data, "panel")
    assert T_panel[2, 3] == pytest.approx(geo.rack_top_z + 0.005, abs=1e-3)
    np.testing.assert_allclose(T_panel[:3, 2], [0.0, 0.0, 1.0], atol=1e-6)


def test_panel_rests_on_the_rack_without_sliding(model, data):
    start = scene.body_pose(model, data, "panel")[:3, 3].copy()
    data.ctrl[:] = data.qpos[:6]
    for _ in range(500):
        mujoco.mj_step(model, data)
    end = scene.body_pose(model, data, "panel")[:3, 3]
    assert np.linalg.norm(end - start) < 2e-3


def test_physics_and_control_rates(model):
    assert model.opt.timestep == pytest.approx(0.002)
    assert scene.CONTROL_HZ == 10
    assert scene.SUBSTEPS == 50


def test_target_marker_is_thinner_than_the_panel_so_a_placed_panel_stays_visible(model):
    marker = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_geom")
    panel = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "panel_geom")
    assert model.geom_size[marker][2] < 0.5 * model.geom_size[panel][2]
    np.testing.assert_allclose(model.geom_size[marker][:2], model.geom_size[panel][:2])


def test_no_comment_points_at_an_outside_document_and_logs_stay_out_of_the_repository():
    import re
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    for path in [*repo.glob("drywall/*.py"), *repo.glob("scripts/*"), *repo.glob("tests/*.py")]:
        for line in path.read_text().splitlines():
            if re.search(r"\bthe brief\b", line) and "re.search" not in line:
                raise AssertionError(f"{path.name}: {line.strip()}")
    assert "results/logs/" in (repo / ".gitignore").read_text().splitlines()
