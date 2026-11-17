"""The arm's scene (`simgap.sim.scene`) builds both D1 variants with the numbers in `constants.py`, and holds poses.

Physics checks run in C MuJoCo. The last test checks that MuJoCo Warp, which Playground trains on, steps the scene the
same way on CPU.
"""

import mujoco
import numpy as np
import pytest

from simgap.sim import constants as C
from simgap.sim import scene

HOLD_BUDGET = np.radians(0.5)  # the droop budget KP was chosen for (constants.py)

# The truncated arm's worst shoulder gravity load (2.58 N*m) is at shoulder 0.843, elbow 1.18 rad.
TRUNCATED_POSES = [(0.0, 0.0, 0.0), (0.5, 0.843, 1.18), (-1.0, -1.0, 1.5)]
FULL_LOW_LOAD_POSE = (0.0, -1.0, 1.5)  # 0.1 N*m at the shoulder, 1.2 at the elbow
FULL_WORST_POSE = (0.0, 0.843, 0.569)  # 6.5 N*m at the shoulder, above its 5.2 N*m cap


@pytest.fixture(scope="module", params=C.VARIANTS)
def variant(request) -> str:
    return request.param


@pytest.fixture(scope="module")
def model(variant) -> mujoco.MjModel:
    return scene.arm(variant).compile()


def joint_id(m: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)


def settle(m: mujoco.MjModel, pose, seconds: float, ctrl=None) -> mujoco.MjData:
    """Start at rest at `pose`, command `ctrl` (default: the pose itself), and step for `seconds`."""
    d = mujoco.MjData(m)
    d.qpos[:] = pose
    d.ctrl[:] = pose if ctrl is None else ctrl
    for _ in range(round(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
    return d


def test_only_the_driven_joints_and_motors(model):
    assert [model.joint(i).name for i in range(model.njnt)] == list(C.DRIVEN)
    assert [model.actuator(i).name for i in range(model.nu)] == list(C.DRIVEN)
    assert model.nq == model.nv == 3


def test_joint_numbers_come_from_constants(model):
    for i, name in enumerate(C.DRIVEN):
        j = joint_id(model, name)
        dof = model.jnt_dofadr[j]
        assert model.actuator_trnid[i, 0] == j
        assert model.dof_armature[dof] == pytest.approx(C.ARMATURE[name])
        assert model.dof_damping[dof] == pytest.approx(C.DAMPING[name])
        assert model.dof_frictionloss[dof] == pytest.approx(C.FRICTIONLOSS[name])
        # The cap replaces the URDF's 5 N*m effort placeholder.
        assert model.jnt_actfrclimited[j]
        assert model.jnt_actfrcrange[j] == pytest.approx([-C.TORQUE_CAP[name], C.TORQUE_CAP[name]])
        assert model.actuator_gainprm[i, 0] == pytest.approx(C.KP[name])
        assert model.actuator_biasprm[i, :3] == pytest.approx([0.0, -C.KP[name], -C.KD[name]])
        assert model.actuator_ctrllimited[i]
        assert model.actuator_ctrlrange[i] == pytest.approx(model.jnt_range[j])
    assert model.opt.timestep == C.TIMESTEP
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST


def test_collisions_off(model):
    assert not model.geom_contype.any()
    assert not model.geom_conaffinity.any()


def test_tip_site_where_the_urdf_puts_it(variant, model):
    raw_spec = mujoco.MjSpec.from_file(str(scene.URDF))
    raw_spec.compiler.fusestatic = False  # keep the jointless tool0 body so its frame can be read
    raw = raw_spec.compile()
    raw_data = mujoco.MjData(raw)
    mujoco.mj_forward(raw, raw_data)
    expected = raw_data.body("forearm_link" if variant == "truncated" else "tool0").xpos

    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    assert d.site(scene.TIP_SITE).xpos == pytest.approx(expected, abs=1e-6)


def test_tip_plate_mass():
    m = scene.arm("truncated").compile()
    full = scene.arm("full").compile()
    shoulder = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "shoulder_link")
    elbow = mujoco.mj_name2id(full, mujoco.mjtObj.mjOBJ_BODY, "elbow_link")
    # Truncated = the full arm minus everything welded past the elbow, plus the plate.
    raw_spec = mujoco.MjSpec.from_file(str(scene.URDF))
    raw_spec.compiler.fusestatic = False
    raw = raw_spec.compile()
    elbow_alone = raw.body_mass[mujoco.mj_name2id(raw, mujoco.mjtObj.mjOBJ_BODY, "elbow_link")]
    past_elbow = full.body_subtreemass[elbow] - elbow_alone
    assert m.body_subtreemass[shoulder] == pytest.approx(
        full.body_subtreemass[mujoco.mj_name2id(full, mujoco.mjtObj.mjOBJ_BODY, "shoulder_link")]
        - past_elbow + C.TIP_PLATE_MASS
    )


def test_link_inertia_ref_matches_the_model():
    """KD is computed from LINK_INERTIA_REF; a submodule bump that moves the masses must update it."""
    m = scene.arm("truncated").compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    full_m = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, full_m)
    link_inertia = np.diag(full_m) - m.dof_armature
    assert link_inertia == pytest.approx([C.LINK_INERTIA_REF[j] for j in C.DRIVEN], rel=0.02)


@pytest.mark.parametrize("pose", TRUNCATED_POSES)
def test_truncated_arm_holds_poses(pose):
    m = scene.arm("truncated").compile()
    d = settle(m, pose, seconds=2.0)
    assert np.abs(d.qpos - pose).max() < HOLD_BUDGET
    assert np.abs(d.qvel).max() < 1e-3  # settled, not passing through


def test_full_arm_holds_a_low_load_pose():
    m = scene.arm("full").compile()
    d = settle(m, FULL_LOW_LOAD_POSE, seconds=2.0)
    assert np.abs(d.qpos - FULL_LOW_LOAD_POSE).max() < HOLD_BUDGET


def test_full_arm_shoulder_sags_where_gravity_exceeds_its_cap():
    """The torque cap is live: the full arm's worst pose needs 6.5 N*m at the shoulder, and the cap is 5.2."""
    m = scene.arm("full").compile()
    d = settle(m, FULL_WORST_POSE, seconds=1.0)
    shoulder = m.jnt_qposadr[joint_id(m, "shoulder_pitch")]
    assert abs(d.qpos[shoulder] - FULL_WORST_POSE[1]) > np.radians(2.0)
    # The joint cap clamps the torque reaching the joint (qfrc_actuator). actuator_force is the servo's uncapped
    # demand, so anything that logs motor torque reads qfrc_actuator.
    dof = m.jnt_dofadr[joint_id(m, "shoulder_pitch")]
    assert abs(d.qfrc_actuator[dof]) == pytest.approx(C.TORQUE_CAP["shoulder_pitch"], rel=1e-3)
    assert abs(d.actuator_force[1]) > C.TORQUE_CAP["shoulder_pitch"]


def test_no_spurious_forces(model):
    """With gravity off and every motor told to stay put, nothing moves. Self-contact made base_yaw drift once."""
    gravity = model.opt.gravity.copy()
    model.opt.gravity[:] = 0.0
    try:
        pose = (0.3, -0.5, 1.0)
        d = settle(model, pose, seconds=1.0)
        assert np.abs(d.qpos - pose).max() < 1e-6
    finally:
        model.opt.gravity[:] = gravity  # the fixture is shared across tests


def test_world_keeps_the_arm_and_its_units(variant, model):
    w = scene.world(variant).compile()
    prefixed = [f"{C.ATTACHMENT_PREFIX}{j}" for j in C.DRIVEN]
    assert [w.joint(i).name for i in range(w.njnt)] == prefixed
    assert [w.actuator(i).name for i in range(w.nu)] == prefixed
    # Radians stay radians when the URDF's spec is attached into a fresh one.
    assert w.jnt_range == pytest.approx(model.jnt_range)
    assert not w.geom_contype.any()


def test_world_target_touches_nothing():
    w = scene.world("truncated", target=True).compile()
    assert w.nmocap == 1
    d = mujoco.MjData(w)
    d.qpos[:] = TRUNCATED_POSES[1]
    d.ctrl[:] = TRUNCATED_POSES[1]
    mujoco.mj_forward(w, d)
    before = d.qacc.copy()
    d.mocap_pos[0] = d.site(f"{C.ATTACHMENT_PREFIX}{scene.TIP_SITE}").xpos  # put the target right on the tip
    mujoco.mj_forward(w, d)
    assert d.qacc == pytest.approx(before)
    assert d.ncon == 0


@pytest.mark.parametrize(("variant_name", "pose", "ctrl"), [
    ("truncated", (0.0, 0.0, 0.0), (0.5, 0.6, 1.0)),  # a step command on every joint
    ("full", FULL_WORST_POSE, FULL_WORST_POSE),  # the shoulder against its torque cap
])
def test_mujoco_warp_steps_like_mujoco(variant_name, pose, ctrl):
    """Playground trains on MuJoCo Warp. Its CPU result matches C MuJoCo on our scene: caps, armature, integrator."""
    wp = pytest.importorskip("warp")
    mjw = pytest.importorskip("mujoco_warp")
    m = scene.arm(variant_name).compile()
    steps = 250  # 0.5 s

    expected = settle(m, pose, seconds=steps * m.opt.timestep, ctrl=ctrl).qpos

    start = mujoco.MjData(m)
    start.qpos[:] = pose
    start.ctrl[:] = ctrl
    with wp.ScopedDevice("cpu"):
        wm = mjw.put_model(m)
        wd = mjw.put_data(m, start, nworld=1)
        for _ in range(steps):
            mjw.step(wm, wd)
        wp.synchronize()
        got = wd.qpos.numpy()[0]
    assert got == pytest.approx(expected, abs=1e-3)  # Warp runs in float32
