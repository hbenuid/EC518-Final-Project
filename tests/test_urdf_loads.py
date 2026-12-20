"""The pinned robotic-arm URDF still loads in MuJoCo with the joints this project relies on.

Guards submodule bumps: a renamed joint, a moved mesh or a broken file fails here, before any sim or hardware code
that assumes them. Numbers that are expected to change with the CAD (masses) are range-checked, not pinned.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

URDF = Path(__file__).resolve().parents[1] / "third_party" / "robotic-arm" / "cad" / "robot" / "arm.urdf"

# The revolute joints with a motor (docs/platform/hardware.md); limits in degrees as the URDF states them.
DRIVEN = {
    "base_yaw": (-175.0, 175.0),
    "shoulder_pitch": (-120.0, 67.0),
    "elbow_pitch": (-47.0, 144.0),
    "forearm_roll": (-166.0, 166.0),
    "wrist_pitch": (-150.0, 36.5),
    "wrist_roll": (-166.0, 166.0),
}
JAW_TRAVEL = 0.0105  # m, each jaw either way
ALL_JOINTS = {"base_yaw", "shoulder_pitch", "elbow_pitch", "forearm_roll", "wrist_pitch", "wrist_roll", "jaw_a", "jaw_b"}


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    if not URDF.exists():
        pytest.fail(f"{URDF} missing: run `git submodule update --init`")
    # MuJoCo resolves the URDF's `meshes/<link>.stl` against the file's own folder.
    return mujoco.MjModel.from_xml_path(str(URDF))


def joint_names(m: mujoco.MjModel) -> set[str]:
    return {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)}


def test_joints_present(model):
    assert joint_names(model) == ALL_JOINTS


def test_driven_joint_limits(model):
    for name, (lo, hi) in DRIVEN.items():
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        got = np.degrees(model.jnt_range[j])
        assert got == pytest.approx([lo, hi], abs=0.01), name


def test_jaws_slide_and_mimic(model):
    """scene.py's "all" variant keeps the URDF's one equality as the jaw mimic: jaw_b = -jaw_a."""
    for name in ("jaw_a", "jaw_b"):
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE
        assert model.jnt_range[j] == pytest.approx([-JAW_TRAVEL, JAW_TRAVEL])
    assert model.neq == 1 and model.eq_type[0] == mujoco.mjtEq.mjEQ_JOINT
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.eq_obj1id[0]),
             mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.eq_obj2id[0])]
    assert names == ["jaw_b", "jaw_a"]
    assert model.eq_data[0, :2] == pytest.approx([0.0, -1.0])


def test_fixed_base_and_plausible_mass(model):
    assert model.nq == len(ALL_JOINTS)  # no free joint: the base is fixed to the world
    # The URDF importer fuses the jointless base_link into the world (fusestatic), so weigh what base_yaw turns:
    # 5.25 kg at the pinned commit (6.74 with the base). docs/platform/hardware.md has the per-link masses.
    moving = model.body_subtreemass[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "shoulder_link")]
    assert 4.0 < moving < 7.0


def test_steps(model):
    d = mujoco.MjData(model)
    for _ in range(100):
        mujoco.mj_step(model, d)
    assert np.all(np.isfinite(d.qpos))
