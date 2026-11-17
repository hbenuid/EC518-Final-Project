"""The simulated joint's command path, and where the arm can hold itself (docs/methods.md, "The simulated joint").

The real MKS driver in position mode (0xF5) never jumps to a new target. It ramps the motor there: the speed rises
by 1 RPM every (256 - acc) * 50 us up to the commanded speed, then falls the same way to stop on the target (MKS
manual V1.0.9 §9.1). `Ramp` is that trapezoidal profile in joint space, under the session caps from
`configs/limits.toml`. Its output drives the position servo of `scene.py` through `servo_ctrl`.

Without the ramp, a jump in the target saturates the servo at its torque cap and the joint overshoots by up to 2x
the move (S2 in PLAN.md).
"""

import tomllib
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from simgap.sim import constants as C

LIMITS = Path(__file__).resolve().parents[3] / "configs" / "limits.toml"

KP = np.array([C.KP[j] for j in C.DRIVEN])
KD = np.array([C.KD[j] for j in C.DRIVEN])


@dataclass(frozen=True)
class Caps:
    """Joint-space motion caps for a session."""

    speed: float  # rad/s
    accel: float  # rad/s^2


def session_caps(path: Path = LIMITS) -> Caps:
    with path.open("rb") as f:
        joint = tomllib.load(f)["joint"]
    return Caps(speed=np.radians(joint["max_speed_deg_s"]), accel=np.radians(joint["max_accel_deg_s2"]))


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


def servo_ctrl(pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
    """The servo target that tracks a moving ramp without lag.

    MuJoCo's position actuator gives Kp*(ctrl - q) - D*q'. Shifting the target by (D/Kp)*r' turns that into
    Kp*(r - q) + D*(r' - q'), so the damping acts on the tracking error's rate, and a joint moving at 60 deg/s does not
    trail its ramp by D*r'/Kp (2 deg at the shoulder). *[ours]*, not in [3]'s Eq. 1.
    """
    return pos + KD / KP * vel


def holdable(model: mujoco.MjModel, q, prefix: str = "", data: mujoco.MjData | None = None) -> bool:
    """Whether the arm can hold pose `q` (the driven joints, in DRIVEN order) with margin.

    Every driven joint's gravity load is within HOLD_MARGIN of its torque cap, and the tip is at least TABLE_CLEARANCE
    above the table. On the full arm (D1) this rules out about a third of the shoulder x elbow range: mostly forward
    lean with the elbow raised, where the shoulder would need more than 80 % of its 6.81 N*m (docs/sim.md).
    """
    d = mujoco.MjData(model) if data is None else data
    joints = [model.joint(f"{prefix}{j}") for j in C.DRIVEN]
    d.qvel[:] = 0.0
    for joint, angle in zip(joints, q, strict=True):
        d.qpos[joint.qposadr[0]] = angle
    mujoco.mj_forward(model, d)  # with no velocity, qfrc_bias is the gravity load
    gravity = np.array([d.qfrc_bias[joint.dofadr[0]] for joint in joints])
    caps = np.array([C.TORQUE_CAP[j] for j in C.DRIVEN])
    return bool(np.all(np.abs(gravity) <= C.HOLD_MARGIN * caps) and d.site(f"{prefix}tip").xpos[2] >= C.TABLE_CLEARANCE)
