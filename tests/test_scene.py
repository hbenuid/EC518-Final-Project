"""The arm's scene (`simgap.sim.scene`) builds every variant with the numbers in `constants.py`, and holds poses.

Physics checks run in C MuJoCo. The last test checks that MuJoCo Warp, which Playground trains on, steps the scene the
same way on CPU.
"""

import mujoco
import numpy as np
import pytest

from simgap.sim import actuator, scene
from simgap.sim import constants as C

HOLD_BUDGET = np.radians(0.5)  # the droop budget KP was chosen for (constants.py)
JAW_BUDGET = 1e-4  # m, for the jaw, which carries no net load

# The truncated arm's worst shoulder gravity load (2.58 N*m) is at shoulder 0.843, elbow 1.18 rad.
TRUNCATED_POSES = [(0.0, 0.0, 0.0), (0.5, 0.843, 1.18), (-1.0, -1.0, 1.5)]
FULL_LOW_LOAD_POSE = (0.0, -1.0, 1.5)  # 0.1 N*m at the shoulder, 1.2 at the elbow
FULL_WORST_POSE = (0.0, 0.843, 0.569)  # 6.47 N*m at the shoulder, 95 % of its 6.81 N*m cap
# Every joint of the "all" arm off zero, the wrist folded down and turned, the jaws 6 mm open: holdable.
ALL_POSES = [(0.3, -0.5, 1.0, 0.8, -1.0, 1.2, 0.006), (-1.0, 0.2, 0.4, -2.0, 0.5, -2.5, -0.01)]
STILL_WRIST = (0.5, -0.8, 1.0, 0.005)  # the wrist and jaw part of the "nothing moves" pose on "all"


@pytest.fixture(scope="module", params=C.VARIANTS)
def variant(request) -> str:
    return request.param


@pytest.fixture(scope="module")
def model(variant) -> mujoco.MjModel:
    return scene.arm(variant).compile()


def joint_id(m: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)


def motor_qpos(m: mujoco.MjModel) -> np.ndarray:
    """The qpos address of each motor's joint, in actuator order."""
    return m.jnt_qposadr[m.actuator_trnid[:, 0]]


def tolerance(m: mujoco.MjModel, angle: float, length: float = JAW_BUDGET) -> np.ndarray:
    """Per motor: `angle` for a revolute joint, `length` for the jaw."""
    slide = m.jnt_type[m.actuator_trnid[:, 0]] == mujoco.mjtJoint.mjJNT_SLIDE
    return np.where(slide, length, angle)


def at_rest(m: mujoco.MjModel, pose) -> mujoco.MjData:
    """At rest with each motor's joint at `pose` (actuator order), and jaw_b, if any, mimicking jaw_a."""
    d = mujoco.MjData(m)
    d.qpos[motor_qpos(m)] = pose
    for follower, (leader, ratio) in C.MIMIC.items():
        if joint_id(m, follower) >= 0:
            d.joint(follower).qpos[:] = ratio * d.joint(leader).qpos
    return d


def settle(m: mujoco.MjModel, pose, seconds: float, ctrl=None) -> mujoco.MjData:
    """Start at rest at `pose`, command `ctrl` (default: the pose itself), and step for `seconds`."""
    d = at_rest(m, pose)
    d.ctrl[:] = pose if ctrl is None else ctrl
    for _ in range(round(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
    return d


def still_pose(m: mujoco.MjModel) -> tuple:
    return (0.3, -0.5, 1.0) + (STILL_WRIST if m.nu == len(C.JOINTS) else ())


def test_only_the_variants_joints_and_motors(variant, model):
    motors = C.MOTORS[variant]
    joints = motors + (tuple(C.MIMIC) if variant == "all" else ())
    assert [model.joint(i).name for i in range(model.njnt)] == list(joints)
    assert [model.actuator(i).name for i in range(model.nu)] == list(motors)
    assert model.nq == model.nv == len(joints)


def test_joint_numbers_come_from_constants(variant, model):
    for i, name in enumerate(C.MOTORS[variant]):
        j = joint_id(model, name)
        dof = model.jnt_dofadr[j]
        assert model.actuator_trnid[i, 0] == j
        assert model.dof_armature[dof] == pytest.approx(C.ARMATURE[name])
        assert model.dof_damping[dof] == pytest.approx(C.DAMPING[name])
        assert model.dof_frictionloss[dof] == pytest.approx(C.FRICTIONLOSS[name])
        # The cap replaces the URDF's effort placeholder.
        assert model.jnt_actfrclimited[j]
        assert model.jnt_actfrcrange[j] == pytest.approx([-C.TORQUE_CAP[name], C.TORQUE_CAP[name]])
        assert model.actuator_gainprm[i, 0] == pytest.approx(C.KP[name])
        assert model.actuator_biasprm[i, :3] == pytest.approx([0.0, -C.KP[name], -C.KD[name]])
        assert model.actuator_ctrllimited[i]
        assert model.actuator_ctrlrange[i] == pytest.approx(model.jnt_range[j])
    assert model.opt.timestep == C.TIMESTEP
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST


def test_constants_cover_every_motor():
    """Envs read the joint numbers by name, for every motor of every variant."""
    tables = [C.REDUCTION, C.ROTOR_INERTIA, C.HOLDING_TORQUE, C.DRIVE_EFFICIENCY, C.ARMATURE, C.TORQUE_CAP, C.KP,
              C.LINK_INERTIA_MAX, C.KD, C.DAMPING, C.FRICTIONLOSS]
    for table in tables:
        assert set(table) == set(C.JOINTS)
    assert set(C.MOTORS) == set(C.VARIANTS)
    assert C.DEFAULT_VARIANT in C.VARIANTS


def test_all_arm_keeps_the_jaw_mimic():
    """jaw_b has no motor and no numbers of its own; the mimic equality, stiffened, ties it to -jaw_a."""
    m = scene.arm("all").compile()
    assert m.neq == 1 and m.eq(scene.JAW_MIMIC).type == mujoco.mjtEq.mjEQ_JOINT
    eq = m.eq(scene.JAW_MIMIC)
    assert (m.joint(eq.obj1id[0]).name, m.joint(eq.obj2id[0]).name) == ("jaw_b", "jaw_a")
    assert eq.data[:2] == pytest.approx([0.0, -1.0])
    assert eq.solref == pytest.approx(C.MIMIC_SOLREF)
    assert eq.solimp == pytest.approx(C.MIMIC_SOLIMP)
    jaw_b = m.joint("jaw_b")
    assert not m.jnt_actfrclimited[jaw_b.id]
    assert m.dof_armature[jaw_b.dofadr[0]] == m.dof_damping[jaw_b.dofadr[0]] == m.dof_frictionloss[jaw_b.dofadr[0]] == 0.0

    d = settle(m, ALL_POSES[0], seconds=2.0)  # the jaws 6 mm open, the wrist turned
    assert d.joint("jaw_b").qpos[0] == pytest.approx(-d.joint("jaw_a").qpos[0], abs=3e-5)
    closed = ALL_POSES[0][:-1] + (0.0,)
    d = at_rest(m, closed)
    for k in range(1000):  # jaw_a swept 16 mm at 0.5 Hz from closed: jaw_b keeps up
        d.ctrl[:] = closed
        d.ctrl[-1] = 0.008 * np.sin(np.pi * k * m.opt.timestep)
        mujoco.mj_step(m, d)
        assert d.joint("jaw_b").qpos[0] == pytest.approx(-d.joint("jaw_a").qpos[0], abs=5e-5)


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


def test_all_arm_weighs_what_the_full_arm_does():
    """Freeing the wrist moves no mass: the same 5.25 kg turns with base_yaw."""
    full, all_ = scene.arm("full").compile(), scene.arm("all").compile()
    assert all_.body("shoulder_link").subtreemass == pytest.approx(full.body("shoulder_link").subtreemass)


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


@pytest.mark.parametrize("pose", ALL_POSES)
def test_all_arm_holds_poses_with_every_joint_off_zero(pose):
    m = scene.arm("all").compile()
    assert actuator.holdable(m, pose, joints=C.JOINTS)
    d = settle(m, pose, seconds=2.0)
    assert np.all(np.abs(d.qpos[motor_qpos(m)] - pose) < tolerance(m, HOLD_BUDGET))
    assert np.abs(d.qvel).max() < 1e-3


def test_torque_cap_is_live():
    """A raw jump in the target (no ramp) asks the shoulder for far more than its cap; the joint gets the cap."""
    m = scene.arm("full").compile()
    dof = m.jnt_dofadr[joint_id(m, "shoulder_pitch")]
    d = mujoco.MjData(m)
    d.qpos[:] = FULL_LOW_LOAD_POSE
    d.ctrl[:] = FULL_LOW_LOAD_POSE
    d.ctrl[1] += 0.5
    mujoco.mj_step(m, d)
    # The joint cap clamps the torque reaching the joint (qfrc_actuator). actuator_force is the servo's uncapped
    # demand, so anything that logs motor torque reads qfrc_actuator.
    assert abs(d.qfrc_actuator[dof]) == pytest.approx(C.TORQUE_CAP["shoulder_pitch"], rel=1e-6)
    assert abs(d.actuator_force[1]) > 10 * C.TORQUE_CAP["shoulder_pitch"]


def test_full_arm_holds_its_worst_pose_just_inside_the_cap():
    """With 0.59 N*m motors the shoulder's cap (6.81 N*m) covers the full arm's worst pose (6.47), barely."""
    m = scene.arm("full").compile()
    d = settle(m, FULL_WORST_POSE, seconds=2.0)
    assert np.abs(d.qpos - FULL_WORST_POSE).max() < np.radians(1.0)


def test_no_spurious_forces(model):
    """With gravity off and every motor told to stay put, nothing moves. Self-contact made base_yaw drift once."""
    gravity = model.opt.gravity.copy()
    model.opt.gravity[:] = 0.0
    try:
        pose = still_pose(model)
        start = at_rest(model, pose).qpos.copy()
        d = settle(model, pose, seconds=1.0)
        assert np.abs(d.qpos - start).max() < 1e-6
    finally:
        model.opt.gravity[:] = gravity  # the fixture is shared across tests


def test_world_keeps_the_arm_and_its_units(variant, model):
    w = scene.world(variant).compile()
    assert [w.joint(i).name for i in range(w.njnt)] == [f"{C.ATTACHMENT_PREFIX}{model.joint(i).name}" for i in range(model.njnt)]
    assert [w.actuator(i).name for i in range(w.nu)] == [f"{C.ATTACHMENT_PREFIX}{j}" for j in C.MOTORS[variant]]
    # Radians stay radians when the URDF's spec is attached into a fresh one.
    assert w.jnt_range == pytest.approx(model.jnt_range)
    assert not w.geom_contype.any()
    assert w.neq == model.neq  # the jaw mimic survives the attach, on "all"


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
    ("full", FULL_LOW_LOAD_POSE, (0.0, -0.5, 1.5)),  # a raw 0.5 rad jump: the shoulder at its torque cap
    ("all", (0.0, -0.5, 1.0, 0.0, -0.5, 0.0, 0.0), (0.3, -0.3, 1.2, 0.4, -0.2, 0.5, 0.006)),  # with the jaw mimic
])
def test_mujoco_warp_steps_like_mujoco(variant_name, pose, ctrl):
    """Playground trains on MuJoCo Warp. Its CPU result matches C MuJoCo on our scene: caps, armature, integrator,
    and the jaw mimic's equality."""
    wp = pytest.importorskip("warp")
    mjw = pytest.importorskip("mujoco_warp")
    m = scene.arm(variant_name).compile()
    steps = 250  # 0.5 s

    expected = settle(m, pose, seconds=steps * m.opt.timestep, ctrl=ctrl).qpos

    start = at_rest(m, pose)
    start.ctrl[:] = ctrl
    with wp.ScopedDevice("cpu"):
        wm = mjw.put_model(m)
        wd = mjw.put_data(m, start, nworld=1)
        for _ in range(steps):
            mjw.step(wm, wd)
        wp.synchronize()
        got = wd.qpos.numpy()[0]
    assert got == pytest.approx(expected, abs=1e-3)  # Warp runs in float32
