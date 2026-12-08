"""The command path (`simgap.sim.actuator`): the MKS-like ramp, the servo target, and where the arm can hold itself.

The closed-loop tests run the full arm (D1), and the "all" arm's wrist and gripper, through slider-like goal jumps.
Before the ramp, a 0.5 rad jump at the shoulder overshot by 96 % on the truncated arm and 205 % on the full one.
"""

import itertools
import json

import mujoco
import numpy as np
import pytest

from simgap.sim import actuator, scene
from simgap.sim import constants as C

DT = C.TIMESTEP
CAPS = actuator.session_caps()            # the three DRIVEN joints', as the dashboard saved them
ONE = actuator.Caps(speed=np.radians(60.0), accel=np.radians(200.0))   # the ramp's own tests: any caps do
CAP = np.array([C.TORQUE_CAP[j] for j in C.DRIVEN])
ALL_CAPS = actuator.session_caps(joints=C.JOINTS)
ALL_CAP = np.array([C.TORQUE_CAP[j] for j in C.JOINTS])

# On "all": (start pose, joint, goal for that joint), every motor in C.JOINTS order. Each starts and ends where the arm
# holds itself. The wrist joints and the jaw each move across most of their range, and the shoulder moves with the
# wrist stretched out ahead, where the wrist adds to its load.
WRIST_OUT = (0.0, -0.4, 0.3, 0.0, 0.6, 0.0, 0.0)
ALL_MOVES = [
    ((0.0, -0.4, 0.8, -2.5, -0.5, 0.0, 0.0), 3, 2.5),
    ((0.0, -0.4, 0.8, 1.0, -2.4, 0.0, 0.0), 4, 0.5),
    ((0.0, -0.4, 0.8, 0.0, -1.0, 2.6, 0.0), 5, -2.6),
    ((0.0, -0.4, 0.8, 0.5, -1.0, 0.5, -0.01), 6, 0.01),
    (WRIST_OUT, 1, -1.0),
]

# (start pose, joint, goal for that joint): each starts and ends where the full arm can hold itself.
MOVES = [
    ((0.0, -0.4, 0.8), 0, 1.0),
    ((0.0, -0.4, 0.8), 0, -2.0),
    ((0.0, -0.9, 0.6), 1, -0.1),
    ((0.0, -0.1, 0.4), 1, -1.0),
    ((0.0, -0.5, 0.0), 2, 1.4),
    ((0.0, -0.5, 1.4), 2, -0.6),
    ((0.0, -0.3, -0.3), 1, 0.4),  # into the forward lean that 0.59 N*m motors opened up
]


@pytest.fixture(scope="module")
def full() -> mujoco.MjModel:
    return scene.arm("full").compile()


@pytest.fixture(scope="module")
def all_arm() -> mujoco.MjModel:
    return scene.arm("all").compile()


SHOULDER_ELBOW = 24  # the coarser grid for checks that sweep the wrist at every pose


def shoulder_elbow(m: mujoco.MjModel, n: int) -> list[tuple[float, float]]:
    return list(itertools.product(np.linspace(*m.jnt_range[1], n), np.linspace(*m.jnt_range[2], n)))


def wrist_grid(m: mujoco.MjModel, n: int = C.FREE_GRID):
    return itertools.product(*[np.linspace(*m.joint(j).range, n) for j in C.WRIST])


@pytest.fixture(scope="module")
def free_wrist(all_arm):
    """Over a shoulder x elbow grid: whether "all" holds itself whatever the wrist does, at FREE_GRID."""
    poses = shoulder_elbow(all_arm, SHOULDER_ELBOW)
    ok = [actuator.holdable(all_arm, (0.0, qs, qe), free=C.WRIST) for qs, qe in poses]
    return np.array(poses), np.array(ok)


@pytest.fixture(scope="module")
def grid(full):
    """The full arm over a shoulder x elbow grid: whether it can hold each pose, its gravity load and link inertia."""
    d = mujoco.MjData(full)
    shoulder = np.linspace(*full.jnt_range[1], 48)
    elbow = np.linspace(*full.jnt_range[2], 48)
    poses, ok, gravity, inertia = [], [], [], []
    mass = np.zeros((full.nv, full.nv))
    for qs in shoulder:
        for qe in elbow:
            q = (0.0, qs, qe)
            ok.append(actuator.holdable(full, q, data=d))  # leaves d at q with no velocity
            mujoco.mj_fullM(full, d, mass)
            poses.append(q)
            gravity.append(d.qfrc_bias.copy())
            inertia.append(np.diag(mass) - full.dof_armature)
    return np.array(poses), np.array(ok), np.array(gravity), np.array(inertia)


def motor_qpos(m: mujoco.MjModel) -> np.ndarray:
    """The qpos address of each motor's joint, in actuator order."""
    return m.jnt_qposadr[m.actuator_trnid[:, 0]]


def run_ramp(m: mujoco.MjModel, start, goal, seconds: float, ramp: actuator.Ramp | None = None,
             joints=C.DRIVEN):
    """Drive the servos on `joints` (every motor of `m`) through the ramp toward `goal`, from rest at `start`, with
    jaw_b, if any, mimicking jaw_a. Yields (data, ramp position) after each step."""
    d = mujoco.MjData(m)
    d.qpos[motor_qpos(m)] = start
    if "jaw_a" in joints:
        d.joint("jaw_b").qpos[:] = C.MIMIC["jaw_b"][1] * d.joint("jaw_a").qpos
    ramp = actuator.Ramp(start, actuator.session_caps(joints=joints)) if ramp is None else ramp
    for _ in range(round(seconds / DT)):
        pos, vel = ramp.step(goal, DT)
        d.ctrl[:] = actuator.servo_ctrl(pos, vel, joints)
        mujoco.mj_step(m, d)
        yield d, pos


# ---- the ramp on its own ----------------------------------------------------------------------------------------


def test_session_caps_are_the_dashboards_speeds_and_ramps():
    """The sim moves each joint as the real arm does (Dec 7): its saved normal speed, and its saved board ramp `acc`
    through its reduction. The jaw, which the dashboard does not drive, takes configs/limits.toml's [gripper]."""
    saved = json.loads(actuator.ARM_SETTINGS.read_text())["joints"]
    for k, j in enumerate(C.JOINTS[:6]):
        speed = min(saved[j]["speed_dps"], saved[j]["max_speed_dps"])
        assert ALL_CAPS.speed[k] == pytest.approx(np.radians(speed)), j
        assert ALL_CAPS.accel[k] == pytest.approx(actuator.ramp_accel(saved[j]["acc"], C.REDUCTION[j])), j
    assert ALL_CAPS.speed[6] == pytest.approx(0.020) and ALL_CAPS.accel[6] == pytest.approx(0.200)
    assert CAPS.speed == pytest.approx(ALL_CAPS.speed[:3]) and CAPS.accel == pytest.approx(ALL_CAPS.accel[:3])


def test_ramp_accel_is_the_mks_ramp():
    """acc 1 through the shoulder's 21:1 is 22.4 deg/s^2 (1 RPM every 12.75 ms at the motor); acc 0 is no ramp."""
    assert np.degrees(actuator.ramp_accel(1, 21.0)) == pytest.approx(22.41, abs=0.01)
    with pytest.raises(ValueError):
        actuator.ramp_accel(0, 21.0)


def test_wrist_roll_cap_is_its_drivers_slowest_ramp():
    """MKS `acc` raises the speed 1 RPM every (256 - acc) * 50 us (manual V1.0.9 §9.1). At acc = 1, through
    wrist_roll's 2:1, that is the cap, never more, so the driver and the sim's ramp agree."""
    rpm_per_s = 1.0 / ((256 - 1) * 50e-6)
    at_joint = np.radians(rpm_per_s * 6.0 / C.REDUCTION["wrist_roll"])  # 1 RPM/s is 6 deg/s^2 at the motor
    assert at_joint <= ALL_CAPS.accel[5] < at_joint * 1.001


def ramp_trace(start, goals, seconds):
    """Positions and velocities of a 1-joint ramp; `goals(t)` gives the goal at time t."""
    ramp = actuator.Ramp([start], ONE)
    pos, vel, goal = [], [], []
    for k in range(round(seconds / DT)):
        goal.append(goals(k * DT))
        p, v = ramp.step([goal[-1]], DT)
        pos.append(p[0])
        vel.append(v[0])
    return np.array(pos), np.array(vel), np.array(goal)


def assert_accel_capped(pos, vel, goal):
    """|dv| <= a*dt every step, except the step that lands on the goal: a stop rarely ends on a whole step, and the
    landing takes up to one more a*dt (a 0.01 rad/s step, which the servo does not feel)."""
    dv = np.abs(np.diff(np.concatenate([[0.0], vel])))
    landing = (pos == goal) & (np.concatenate([[np.nan], pos[:-1]]) != goal)
    assert dv[~landing].max() <= ONE.accel * DT + 1e-9
    assert dv[landing].max(initial=0.0) <= 2 * ONE.accel * DT


@pytest.mark.parametrize("distance", [1.0, -0.05])  # a trapezoid, and a short triangle that never reaches the cap
def test_ramp_is_a_capped_trapezoid_that_stops_on_the_goal(distance):
    pos, vel, goal = ramp_trace(0.0, lambda t: distance, seconds=2.0)
    assert np.abs(vel).max() <= ONE.speed + 1e-9
    assert_accel_capped(pos, vel, goal)
    assert np.sign(distance) * (pos - distance).max() <= 1e-12  # never passes the goal
    assert pos[-1] == distance and vel[-1] == 0.0
    # It arrives when the ideal profile does: d/v + v/a, or 2*sqrt(d/a) when it never reaches the speed cap.
    d = abs(distance)
    ideal = d / ONE.speed + ONE.speed / ONE.accel if d > ONE.speed**2 / ONE.accel else 2 * np.sqrt(d / ONE.accel)
    arrived = (np.argmax(pos == distance) + 1) * DT
    assert arrived == pytest.approx(ideal, abs=0.02)


def test_ramp_turns_around_when_the_goal_moves_behind_it():
    pos, vel, goal = ramp_trace(0.0, lambda t: 1.0 if t < 0.5 else -0.3, seconds=3.0)
    assert_accel_capped(pos, vel, goal)
    assert pos[-1] == -0.3
    assert pos[300:].min() >= -0.3 - 1e-12  # comes back without passing the new goal


def test_ramp_moves_each_joint_on_its_own():
    ramp = actuator.Ramp([0.0, 0.0, 0.0], ONE)
    for _ in range(round(2.0 / DT)):
        pos, _ = ramp.step([0.5, 0.0, -1.0], DT)
    assert pos == pytest.approx([0.5, 0.0, -1.0])


def test_servo_ctrl_adds_velocity_feedforward():
    pos, vel = np.array([0.1, 0.2, 0.3]), np.array([1.0, -1.0, 0.0])
    expected = pos + np.array([C.KD[j] / C.KP[j] for j in C.DRIVEN]) * vel
    assert actuator.servo_ctrl(pos, vel) == pytest.approx(expected)
    pos, vel = np.linspace(-1.0, 1.0, 7), np.linspace(1.0, -1.0, 7)
    expected = pos + np.array([C.KD[j] / C.KP[j] for j in C.JOINTS]) * vel
    assert actuator.servo_ctrl(pos, vel, C.JOINTS) == pytest.approx(expected)


# ---- where the full arm can hold itself, and the gains tuned for it -----------------------------------------------


def test_holdable(full):
    assert actuator.holdable(full, (0.0, 0.0, 0.0))
    assert not actuator.holdable(full, (0.0, 0.843, 0.569))  # needs 6.47 N*m at the shoulder; 80 % of its cap is 5.45
    assert not actuator.holdable(full, (0.0, 1.169, 0.57))  # the tip is on the table
    truncated = scene.arm("truncated").compile()
    assert actuator.holdable(truncated, (0.0, 0.843, 1.18))  # the truncated arm's worst gravity pose


def test_full_arm_holds_itself_in_about_two_thirds_of_its_range(grid):
    _, ok, _, _ = grid
    assert 0.60 < ok.mean() < 0.76  # 68 % on a finer grid (docs/sim.md)


def test_link_inertia_max_matches_the_model(grid):
    """KD is critical damping at LINK_INERTIA_MAX; a submodule bump that moves the masses must update it."""
    _, ok, _, inertia = grid
    assert inertia[ok].max(axis=0) == pytest.approx([C.LINK_INERTIA_MAX[j] for j in C.DRIVEN], rel=0.05)


def test_holds_the_heaviest_holdable_pose_within_the_droop_budget(full, grid):
    poses, ok, gravity, _ = grid
    worst = poses[ok][np.argmax(np.abs(gravity[ok][:, 1]))]
    *_, (d, _) = run_ramp(full, worst, worst, seconds=2.0)
    assert np.abs(d.qpos - worst).max() < np.radians(0.5)


# ---- the "all" arm: the same masses, so the same region with the wrist at 0; a little less with the wrist free ------


def test_all_arm_with_the_wrist_at_zero_holds_where_the_full_arm_does(all_arm, grid):
    poses, ok, _, _ = grid
    d = mujoco.MjData(all_arm)  # the wrist and jaws stay at 0
    assert [actuator.holdable(all_arm, q, data=d) for q in poses] == list(ok)


def test_holdable_takes_any_joints_and_keeps_the_mimic(all_arm):
    pose = (0.3, -0.5, 1.0, 0.8, -1.0, 1.2, 0.006)
    d = mujoco.MjData(all_arm)
    assert actuator.holdable(all_arm, pose, data=d, joints=C.JOINTS)
    assert d.qpos[motor_qpos(all_arm)] == pytest.approx(pose)
    assert d.joint("jaw_b").qpos[0] == pytest.approx(-0.006)
    # The wrist's angles can come in through data instead, as an env's hold pose does.
    d = mujoco.MjData(all_arm)
    d.qpos[3:6] = pose[3:6]
    assert actuator.holdable(all_arm, pose[:3], data=d)
    assert d.qpos[3:6] == pytest.approx(pose[3:6])
    # And through the world's prefixed names.
    world = scene.world("all").compile()
    assert actuator.holdable(world, pose, prefix=C.ATTACHMENT_PREFIX, joints=C.JOINTS)
    assert not actuator.holdable(world, (0.0, 0.843, 0.569), prefix=C.ATTACHMENT_PREFIX)


def test_the_wrist_moves_the_shoulder_load_by_a_third_of_a_newton_metre(all_arm):
    """How much the wrist's pose matters to the shoulder: up to 0.36 N*m either way (docs/sim.md), 5 % of its cap."""
    d = mujoco.MjData(all_arm)
    shift = 0.0
    for qs, qe in shoulder_elbow(all_arm, 12):
        d.qpos[:] = 0.0
        d.qpos[1:3] = qs, qe
        mujoco.mj_forward(all_arm, d)
        at_zero = d.qfrc_bias[1]
        for angles in wrist_grid(all_arm):
            d.qpos[3:6] = angles
            mujoco.mj_forward(all_arm, d)
            shift = max(shift, abs(d.qfrc_bias[1] - at_zero))
    assert 0.30 < shift < 0.38


def test_all_arm_holds_itself_whatever_the_wrist_does_in_most_of_its_range(free_wrist):
    _, ok = free_wrist
    assert 0.57 < ok.mean() < 0.71  # 64 % on a 48-point grid, against 67 % with the wrist at 0 (docs/sim.md)


def test_free_wrist_holdable_poses_hold_at_random_wrist_poses(all_arm, free_wrist):
    """Off the FREE_GRID points too: a pose that holds whatever the wrist does holds at wrist angles between them,
    within 1 % of the margin."""
    poses, ok = free_wrist
    rng = np.random.default_rng(0)
    ranges = np.array([all_arm.joint(j).range for j in C.WRIST])
    d = mujoco.MjData(all_arm)
    limit = C.HOLD_MARGIN * ALL_CAP[:6]
    for qs, qe in poses[ok][rng.choice(ok.sum(), 40, replace=False)]:
        for wrist in rng.uniform(ranges[:, 0], ranges[:, 1], size=(10, 3)):
            d.qpos[:] = 0.0
            d.qpos[1:6] = qs, qe, *wrist
            mujoco.mj_forward(all_arm, d)
            assert np.all(np.abs(d.qfrc_bias[:6]) <= 1.01 * limit)
            assert d.site("tip").xpos[2] >= C.TABLE_CLEARANCE - 0.01


def test_wrist_and_jaw_link_inertia_max_matches_the_model(all_arm):
    """The wrist joints' and the jaw's inertia depend only on the joints past them; KD is critical damping at the
    largest. The jaw's counts both jaws, which move together through the mimic."""
    d = mujoco.MjData(all_arm)
    mass = np.zeros((all_arm.nv, all_arm.nv))
    most = np.zeros(4)
    for wp, wr, jaw in itertools.product(np.linspace(*all_arm.joint("wrist_pitch").range, 13),
                                          np.linspace(*all_arm.joint("wrist_roll").range, 13),
                                          np.linspace(*all_arm.joint("jaw_a").range, 3)):
        d.qpos[:] = 0.0
        d.qpos[4:8] = wp, wr, jaw, -jaw
        mujoco.mj_forward(all_arm, d)
        mujoco.mj_fullM(all_arm, d, mass)
        link = np.diag(mass) - all_arm.dof_armature
        most = np.maximum(most, [link[3], link[4], link[5], link[6] + link[7]])
    assert most == pytest.approx([C.LINK_INERTIA_MAX[j] for j in C.WRIST + C.GRIPPER], rel=0.05)


def test_driven_joints_stay_near_critical_damping_with_the_wrist_free(all_arm, free_wrist):
    """KD is critical damping at the full arm's largest inertia. A free wrist adds 1-7 % where the arm holds itself
    whatever the wrist does, which leaves a damping ratio of 0.97 or more: no visible overshoot."""
    poses, ok = free_wrist
    d = mujoco.MjData(all_arm)
    mass = np.zeros((all_arm.nv, all_arm.nv))
    most = np.zeros(3)
    for qs, qe in poses[ok]:
        for angles in wrist_grid(all_arm, 5):
            d.qpos[:] = 0.0
            d.qpos[1:6] = qs, qe, *angles
            mujoco.mj_forward(all_arm, d)
            mujoco.mj_fullM(all_arm, d, mass)
            most = np.maximum(most, np.diag(mass)[:3] - all_arm.dof_armature[:3])
    armature = np.array([C.ARMATURE[j] for j in C.DRIVEN])
    tuned = np.array([C.LINK_INERTIA_MAX[j] for j in C.DRIVEN])
    zeta = np.sqrt((tuned + armature) / (most + armature))
    assert np.all(zeta >= 0.965)
    assert np.all(most <= 1.08 * tuned)


# ---- the closed loop: ramp + servo + arm ------------------------------------------------------------------------


@pytest.mark.parametrize(("start", "joint", "goal"), MOVES)
def test_full_arm_follows_goal_jumps_without_overshoot(full, start, joint, goal):
    target = np.array(start)
    target[joint] = goal
    assert actuator.holdable(full, start) and actuator.holdable(full, target)

    ramp = actuator.Ramp(start, CAPS)
    *_, (d, _) = run_ramp(full, start, start, seconds=1.0, ramp=ramp)  # settle at the start
    settled = d.qpos.copy()
    direction = np.sign(goal - start[joint])
    track = over = 0.0
    at_cap = 0
    seconds = abs(goal - start[joint]) / CAPS.speed[joint] + CAPS.speed[joint] / CAPS.accel[joint] + 1.0
    for d, pos in run_ramp(full, settled, target, seconds, ramp=ramp):
        track = max(track, abs(pos[joint] - d.qpos[joint]))
        over = max(over, direction * (d.qpos[joint] - goal))
        at_cap += np.any(np.abs(d.qfrc_actuator) >= CAP - 1e-9)

    assert np.degrees(over) < 1.0  # includes the droop that gravity adds in the direction of travel
    assert np.degrees(track) < 1.0
    assert np.degrees(abs(d.qpos[joint] - goal)) < 0.5
    assert np.degrees(np.abs(np.delete(d.qpos - settled, joint)).max()) < 0.5
    # Stopping near the edge of the holdable workspace takes the shoulder to 93 % of its cap; allow a brush.
    assert at_cap * DT <= 0.02


@pytest.mark.parametrize(("start", "joint", "goal"), ALL_MOVES)
def test_all_arm_follows_goal_jumps_on_the_wrist_and_gripper(all_arm, start, joint, goal):
    """The full arm's checks, per joint: overshoot and lag within twice the droop budget (0.5 deg, or 0.05 mm for the
    jaw), the end within it. Every other joint stays within the budget of its own target throughout the move, though
    its droop can swing to the other side: a wrist_pitch sweep turns forearm_roll's 0.18 N*m load around."""
    target = np.array(start)
    target[joint] = goal
    assert actuator.holdable(all_arm, start, joints=C.JOINTS) and actuator.holdable(all_arm, target, joints=C.JOINTS)
    budget = np.where(np.arange(len(C.JOINTS)) == 6, 5e-5, np.radians(0.5))
    tol = 2 * budget

    ramp = actuator.Ramp(start, ALL_CAPS)
    *_, (d, _) = run_ramp(all_arm, start, start, seconds=1.0, ramp=ramp, joints=C.JOINTS)
    settled = d.qpos[motor_qpos(all_arm)].copy()
    direction = np.sign(goal - start[joint])
    track = over = 0.0
    at_cap = 0
    speed = ALL_CAPS.speed[joint]
    seconds = abs(goal - start[joint]) / speed + speed / ALL_CAPS.accel[joint] + 1.0
    held = 0.0
    for d, pos in run_ramp(all_arm, settled, target, seconds, ramp=ramp, joints=C.JOINTS):
        q = d.qpos[motor_qpos(all_arm)]
        track = max(track, abs(pos[joint] - q[joint]))
        over = max(over, direction * (q[joint] - goal))
        held = np.maximum(held, np.abs(np.delete(q - target, joint)) / np.delete(budget, joint))
        at_cap += np.any(np.abs(d.qfrc_actuator[:7]) >= ALL_CAP - 1e-9)

    q = d.qpos[motor_qpos(all_arm)]
    assert over < tol[joint]
    assert track < tol[joint]
    assert abs(q[joint] - goal) < budget[joint]
    assert np.all(held < 1.0)
    assert d.joint("jaw_b").qpos[0] == pytest.approx(-q[6], abs=5e-5)
    assert at_cap == 0


# ---- the viewer's model ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["full", "all"])
def test_viewer_goal_sliders_push_on_nothing(variant):
    from simgap.sim import view

    m = view.viewer_model(variant, target=False)
    d = mujoco.MjData(m)
    joints = C.MOTORS[variant]
    motors = [m.actuator(f"{C.ATTACHMENT_PREFIX}{j}").id for j in joints]
    goals = [m.actuator(f"{view.GOAL_PREFIX}{j}").id for j in joints]
    assert all(m.actuator_group[i] == view.HIDDEN_GROUP for i in motors)
    assert all(m.actuator_group[i] == 0 for i in goals)
    d.ctrl[goals] = np.array(m.actuator_ctrlrange[goals, 1]) * 0.7  # goals far away, motors told to stay at 0
    mujoco.mj_forward(m, d)
    assert d.qfrc_actuator == pytest.approx(0.0)


def test_dashboard_range_and_preset_follow_the_saved_settings(tmp_path):
    """URDF = offset + direction * dashboard angle, as robotic_arm's JointSettings.to_urdf, low before high."""
    settings = tmp_path / "arm_settings.json"
    settings.write_text(json.dumps({"joints": {
        "a": {"min_deg": -150.0, "max_deg": 15.0, "preset_deg": 0.0, "urdf_offset_deg": -134.4, "urdf_direction": -1},
        "b": {"min_deg": -70.0, "max_deg": 70.0, "preset_deg": 10.0, "urdf_offset_deg": 178.9, "urdf_direction": 1},
        "c": {"min_deg": None, "max_deg": 5.0},
    }}))
    low, high = actuator.dashboard_range(("a", "b"), settings=settings)
    assert np.degrees(low) == pytest.approx([-149.4, 108.9]) and np.degrees(high) == pytest.approx([15.6, 248.9])
    assert np.degrees(actuator.preset(("a", "b"), settings=settings)) == pytest.approx([-134.4, 188.9])
    with pytest.raises(ValueError, match="no Min / Max"):
        actuator.dashboard_range(("c",), settings=settings)


def test_the_arms_preset_lies_inside_its_dashboard_range():
    joints = C.DRIVEN + C.WRIST
    low, high = actuator.dashboard_range(joints)
    p = actuator.preset(joints)
    assert (low <= p).all() and (p <= high).all()
