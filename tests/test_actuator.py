"""The command path (`simgap.sim.actuator`): the MKS-like ramp, the servo target, and where the arm can hold itself.

The closed-loop tests run the full arm (D1) through slider-like goal jumps. Before the ramp, a 0.5 rad jump at the
shoulder overshot by 96 % on the truncated arm and 205 % on the full one.
"""

import mujoco
import numpy as np
import pytest

from simgap.sim import actuator, scene
from simgap.sim import constants as C

DT = C.TIMESTEP
CAPS = actuator.session_caps()
CAP = np.array([C.TORQUE_CAP[j] for j in C.DRIVEN])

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


def run_ramp(m: mujoco.MjModel, start, goal, seconds: float, ramp: actuator.Ramp | None = None):
    """Drive the servo through the ramp toward `goal`. Yields (data, ramp position) after each step."""
    d = mujoco.MjData(m)
    d.qpos[:] = start
    ramp = actuator.Ramp(start, CAPS) if ramp is None else ramp
    for _ in range(round(seconds / DT)):
        pos, vel = ramp.step(goal, DT)
        d.ctrl[:] = actuator.servo_ctrl(pos, vel)
        mujoco.mj_step(m, d)
        yield d, pos


# ---- the ramp on its own ----------------------------------------------------------------------------------------


def test_session_caps_come_from_configs():
    assert CAPS.speed == pytest.approx(np.radians(60.0))
    assert CAPS.accel == pytest.approx(np.radians(200.0))


def ramp_trace(start, goals, seconds):
    """Positions and velocities of a 1-joint ramp; `goals(t)` gives the goal at time t."""
    ramp = actuator.Ramp([start], CAPS)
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
    assert dv[~landing].max() <= CAPS.accel * DT + 1e-9
    assert dv[landing].max(initial=0.0) <= 2 * CAPS.accel * DT


@pytest.mark.parametrize("distance", [1.0, -0.05])  # a trapezoid, and a short triangle that never reaches the cap
def test_ramp_is_a_capped_trapezoid_that_stops_on_the_goal(distance):
    pos, vel, goal = ramp_trace(0.0, lambda t: distance, seconds=2.0)
    assert np.abs(vel).max() <= CAPS.speed + 1e-9
    assert_accel_capped(pos, vel, goal)
    assert np.sign(distance) * (pos - distance).max() <= 1e-12  # never passes the goal
    assert pos[-1] == distance and vel[-1] == 0.0
    # It arrives when the ideal profile does: d/v + v/a, or 2*sqrt(d/a) when it never reaches the speed cap.
    d = abs(distance)
    ideal = d / CAPS.speed + CAPS.speed / CAPS.accel if d > CAPS.speed**2 / CAPS.accel else 2 * np.sqrt(d / CAPS.accel)
    arrived = (np.argmax(pos == distance) + 1) * DT
    assert arrived == pytest.approx(ideal, abs=0.02)


def test_ramp_turns_around_when_the_goal_moves_behind_it():
    pos, vel, goal = ramp_trace(0.0, lambda t: 1.0 if t < 0.5 else -0.3, seconds=3.0)
    assert_accel_capped(pos, vel, goal)
    assert pos[-1] == -0.3
    assert pos[300:].min() >= -0.3 - 1e-12  # comes back without passing the new goal


def test_ramp_moves_each_joint_on_its_own():
    ramp = actuator.Ramp([0.0, 0.0, 0.0], CAPS)
    for _ in range(round(2.0 / DT)):
        pos, _ = ramp.step([0.5, 0.0, -1.0], DT)
    assert pos == pytest.approx([0.5, 0.0, -1.0])


def test_servo_ctrl_adds_velocity_feedforward():
    pos, vel = np.array([0.1, 0.2, 0.3]), np.array([1.0, -1.0, 0.0])
    expected = pos + np.array([C.KD[j] / C.KP[j] for j in C.DRIVEN]) * vel
    assert actuator.servo_ctrl(pos, vel) == pytest.approx(expected)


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
    seconds = abs(goal - start[joint]) / CAPS.speed + CAPS.speed / CAPS.accel + 1.0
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


# ---- the viewer's model ---------------------------------------------------------------------------------------


def test_viewer_goal_sliders_push_on_nothing():
    from simgap.sim import view

    m = view.viewer_model("full", target=False)
    d = mujoco.MjData(m)
    motors = [m.actuator(f"{C.ATTACHMENT_PREFIX}{j}").id for j in C.DRIVEN]
    goals = [m.actuator(f"{view.GOAL_PREFIX}{j}").id for j in C.DRIVEN]
    assert all(m.actuator_group[i] == view.HIDDEN_GROUP for i in motors)
    assert all(m.actuator_group[i] == 0 for i in goals)
    d.ctrl[goals] = [1.0, -0.5, 0.7]  # goals far away, motors told to stay at the zero pose
    mujoco.mj_forward(m, d)
    assert d.qfrc_actuator == pytest.approx(0.0)
