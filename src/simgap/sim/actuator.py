"""The simulated joint's command path, and where the arm can hold itself (docs/methods.md, "The simulated joint").

The real MKS driver in position mode (0xF5) never jumps to a new target. It ramps the motor there: the speed rises
by 1 RPM every (256 - acc) * 50 us up to the commanded speed, then falls the same way to stop on the target (MKS
manual V1.0.9 §9.1). `Ramp` is that trapezoidal profile in joint space, under the session caps: each joint's speed
and ramp as robotic-arm's dashboard saved them, the ones the real arm runs with (`session_caps`). Its output drives
the position servo of `scene.py` through `servo_ctrl`.

Without the ramp, a jump in the target saturates the servo at its torque cap and the joint overshoots by up to 2x
the move (S2 in docs/project-log.md).

Functions that take `joints` work on any set of motors, in that order: `constants.MOTORS[variant]` for a whole
variant. Their default is the three DRIVEN joints.
"""

import itertools
import json
import math
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from simgap.sim import constants as C

REPO = Path(__file__).resolve().parents[3]
LIMITS = REPO / "configs" / "limits.toml"
# The arm's saved settings, which robotic-arm's dashboard writes and the real arm runs with (simgap.robot.arm). Read
# as a file, not through robotic_arm (the `robot` extra), so the sim needs no motor package: SCC installs only `sim`.
ARM_SETTINGS = REPO / "third_party" / "robotic-arm" / "software" / "control" / "src" / "robotic_arm" / "arm_settings.json"
TICK_S = 50e-6   # the MKS ramp: 1 RPM more every (256 - acc) ticks of 50 us (manual V1.0.9 §9.1)

KP = np.array([C.KP[j] for j in C.DRIVEN])
KD = np.array([C.KD[j] for j in C.DRIVEN])


@dataclass(frozen=True)
class Caps:
    """Joint-space motion caps for a session: one for every joint, or one per joint."""

    speed: float | np.ndarray  # rad/s (m/s for the jaw)
    accel: float | np.ndarray  # rad/s^2 (m/s^2 for the jaw)


@dataclass(frozen=True)
class JointCaps(Caps):
    """Caps with one value per joint, in a joint list's order: what `session_caps` returns."""

    speed: np.ndarray
    accel: np.ndarray


def ramp_accel(acc: int, reduction: float) -> float:
    """The joint's acceleration, rad/s^2, under MKS ramp `acc` (1-255) through `reduction` (motor turns per joint
    turn)."""
    if not 1 <= acc <= 255:
        raise ValueError(f"acc {acc} is no ramp: 1-255")
    return 2 * math.pi / 60 / ((256 - acc) * TICK_S) / reduction


def session_caps(joints: Sequence[str] = C.DRIVEN, settings: Path = ARM_SETTINGS, limits: Path = LIMITS) -> JointCaps:
    """Each joint's caps, in `joints`' order, as the real arm runs (our call, Dec 7: the dashboard's speeds
    and ramps, nothing faster or steeper).

    A revolute joint's speed is its saved normal speed (`speed_dps`, under its Speed limit) and its acceleration is
    its saved board ramp (`acc`) through its reduction: 78 deg/s^2 at base_yaw, 22 at the shoulder, 21 at the elbow,
    105 at forearm_roll and wrist_pitch, 235 at wrist_roll (acc 1). The jaw, which the dashboard does not drive, takes
    `configs/limits.toml`'s [gripper] table, in metres.
    """
    saved = json.loads(settings.read_text())["joints"]
    with limits.open("rb") as f:
        gripper = tomllib.load(f)["gripper"]
    speed, accel = [], []
    for name in joints:
        if name in C.GRIPPER:
            speed.append(gripper["max_speed_mm_s"] * 1e-3)
            accel.append(gripper["max_accel_mm_s2"] * 1e-3)
            continue
        j = saved[name]
        speed.append(math.radians(min(j["speed_dps"], j["max_speed_dps"])))
        accel.append(ramp_accel(j["acc"], C.REDUCTION[name]))
    return JointCaps(speed=np.array(speed), accel=np.array(accel))


def _urdf_deg(saved: dict, deg: float) -> float:
    """The URDF angle of a joint's dashboard angle `deg`, as robotic_arm's `JointSettings.to_urdf` maps it. Read here
    from the file itself: SCC installs no `robot` extra."""
    offset, direction = saved.get("urdf_offset_deg"), saved.get("urdf_direction")
    return (0.0 if offset is None else offset) + (1 if direction is None else direction) * deg


def dashboard_range(joints: Sequence[str], settings: Path = ARM_SETTINGS) -> tuple[np.ndarray, np.ndarray]:
    """Each joint's saved Min / Max on the dashboard, as URDF radians (low, high), in `joints`' order."""
    saved = json.loads(settings.read_text())["joints"]
    low, high = [], []
    for name in joints:
        j = saved[name]
        if j.get("min_deg") is None or j.get("max_deg") is None:
            raise ValueError(f"{name}: the dashboard saved no Min / Max")
        a, b = sorted((_urdf_deg(j, j["min_deg"]), _urdf_deg(j, j["max_deg"])))
        low.append(math.radians(a))
        high.append(math.radians(b))
    return np.array(low), np.array(high)


def preset(joints: Sequence[str], settings: Path = ARM_SETTINGS) -> np.ndarray:
    """Each joint's dashboard preset, where the real arm parks, as URDF radians in `joints`' order."""
    saved = json.loads(settings.read_text())["joints"]
    return np.array([math.radians(_urdf_deg(saved[n], saved[n].get("preset_deg") or 0.0)) for n in joints])


class Ramp:
    """Trapezoidal moves toward a goal, one per joint: |velocity| <= caps.speed, |acceleration| <= caps.accel.

    The goal may change at any step, as a policy's target does every 20 ms. The ramp then turns toward the new goal
    within the acceleration cap, and stops on it.
    """

    def __init__(self, start, caps: Caps):
        self.caps = caps
        self.reset(start)

    def reset(self, start) -> None:
        """Hold still at `start`, e.g. the measured joint angles."""
        self.pos = np.array(start, dtype=float)
        self.vel = np.zeros_like(self.pos)

    def step(self, goal, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Advance by dt toward `goal`. Returns the ramp's position and velocity."""
        speed, accel = self.caps.speed, self.caps.accel
        goal = np.asarray(goal, dtype=float)
        err = goal - self.pos
        # The fastest speed for this step that can still stop on the goal: the session cap, or the discrete braking
        # curve, from v^2/(2a) + v*dt/2 = |err| (braking by a*dt per step after moving v*dt).
        brake = np.sqrt((accel * dt / 2) ** 2 + 2.0 * accel * np.abs(err)) - accel * dt / 2
        reach = np.minimum(speed, brake)
        vel = self.vel + np.clip(np.sign(err) * reach - self.vel, -accel * dt, accel * dt)
        pos = self.pos + vel * dt
        # The last step of a stop crosses the goal by under a*dt^2 (7 urad) while nearly stopped: land on it. A real
        # overshoot (the goal moved closer than the ramp can stop) passes the goal and comes back, within the cap.
        crossed = (np.sign(goal - pos) * np.sign(err) < 0) & (np.abs(vel) <= accel * dt)
        self.pos = np.where(crossed, goal, pos)
        self.vel = np.where(crossed, 0.0, vel)
        return self.pos.copy(), self.vel.copy()


def servo_ctrl(pos: np.ndarray, vel: np.ndarray, joints: Sequence[str] = C.DRIVEN) -> np.ndarray:
    """The servo target that tracks a moving ramp without lag, for the motors on `joints`.

    MuJoCo's position actuator gives Kp*(ctrl - q) - D*q'. Shifting the target by (D/Kp)*r' turns that into
    Kp*(r - q) + D*(r' - q'), so the damping acts on the tracking error's rate, and a joint moving at 60 deg/s does not
    trail its ramp by D*r'/Kp (2 deg at the shoulder). *[ours]*, not in [3]'s Eq. 1.
    """
    return pos + np.array([C.KD[j] / C.KP[j] for j in joints]) * vel


def holdable(
    model: mujoco.MjModel,
    q,
    prefix: str = "",
    data: mujoco.MjData | None = None,
    joints: Sequence[str] = C.DRIVEN,
    free: Sequence[str] = (),
) -> bool:
    """Whether the arm can hold pose `q` with margin.

    q gives the angles of `joints`, in that order: by default the three DRIVEN joints. Every other joint keeps its
    angle in `data` (0, the capture pose, in a fresh MjData), and a mimic joint follows its leader. The pose holds when
    every motor's gravity load is within HOLD_MARGIN of its torque cap, and the tip is at least TABLE_CLEARANCE above
    the table. On the full arm (D1) this rules out about a third of the shoulder x elbow range: mostly forward lean
    with the elbow raised, where the shoulder would need more than 80 % of its 6.81 N*m (docs/sim.md).

    free: joints whose angle must not matter, such as `constants.WRIST` when a policy moves the wrist. The pose then
    holds only if it holds at every combination of FREE_GRID angles across each free joint's range. On "all", the
    wrist moves the shoulder's load by up to 0.36 N*m and swings the tip, so with the wrist free the arm holds in 64 %
    of shoulder x elbow, against 67 % with the wrist at 0 (docs/sim.md).

    data is left at the last pose checked, at rest: with nothing free, the pose q.
    """
    d = mujoco.MjData(model) if data is None else data
    joint = {j: model.joint(f"{prefix}{j}") for j in C.JOINTS + tuple(C.MIMIC) if _has_joint(model, f"{prefix}{j}")}
    motors = [j for j in C.JOINTS if j in joint]
    dofs = [joint[j].dofadr[0] for j in motors]
    limit = C.HOLD_MARGIN * np.array([C.TORQUE_CAP[j] for j in motors])
    mimics = [(joint[f].qposadr[0], joint[lead].qposadr[0], ratio)
              for f, (lead, ratio) in C.MIMIC.items() if f in joint and lead in joint]
    tip = d.site(f"{prefix}tip")

    d.qvel[:] = 0.0
    for name, angle in zip(joints, q, strict=True):
        d.qpos[joint[name].qposadr[0]] = angle
    free_adr = [joint[j].qposadr[0] for j in free]
    grids = [np.linspace(*model.jnt_range[joint[j].id], C.FREE_GRID) for j in free]
    for angles in itertools.product(*grids):  # one empty combination when nothing is free
        d.qpos[free_adr] = angles
        for follower, leader, ratio in mimics:
            d.qpos[follower] = ratio * d.qpos[leader]
        mujoco.mj_forward(model, d)  # with no velocity, qfrc_bias is the gravity load
        if np.any(np.abs(d.qfrc_bias[dofs]) > limit) or tip.xpos[2] < C.TABLE_CLEARANCE:
            return False
    return True


def _has_joint(model: mujoco.MjModel, name: str) -> bool:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
