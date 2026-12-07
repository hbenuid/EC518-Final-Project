"""The real arm for experiments, over robotic_arm (the arm's driver, PLAN.md D9): session caps, safe box, e-stop.

- **Caps.** Every 0xF5 carries the session caps of `configs/limits.toml` as its speed and MKS `acc`, converted through
  the joint's reduction (docs/sim.md "The simulated joint"), so the driver ramps as the sim's `Ramp` does. Where the
  arm's own saved speed limit (robotic_arm's arm_settings.json) is lower, the move takes that and says so; every
  command's speed and acc go in the trial's cmd.npz, so a sim replay uses what was really sent.
- **Safe box.** `[safe_box]` in `configs/limits.toml`, in the arm's own degrees (as the dashboard shows them). A joint
  with no entry cannot be moved. It narrows the arm's saved limits, which robotic_arm checks too.
- **Stopping.** `connect()` sends 0xF7 to every mapped board on Ctrl+C or any exception. Nothing here drives the
  gripper's PWM (R6 has no driver yet), so there is no PWM to cut.
- **Dry run.** `connect(dry_run=True)` puts simulated MKS boards (robotic_arm.fake, simulate=True) on an in-process
  bus and prints every motion frame instead of reaching the arm.

Before a session: power on, home all six joints in robotic-arm's dashboard, then close the dashboard: one program
owns the adapter. `connect` refuses to move anything until that homing holds (Arm.check_homing), and nothing here
ever homes or zeroes a board (AGENTS.md).
"""

from __future__ import annotations

import math
import tempfile
import time
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from robotic_arm import Arm, CANInterface, JointLimits
from robotic_arm.config import JOINTS, JointConfig
from robotic_arm.motor_driver import Cmd

LIMITS = Path(__file__).resolve().parents[3] / "configs" / "limits.toml"
TX_GAP_S = 0.001   # the shortest gap between two frames to one board: robotic-arm's dashboard/bus.py measured it
MOTION = {Cmd.MOVE_TO_AXIS, Cmd.MOVE_RELATIVE_AXIS, Cmd.SPEED, Cmd.EMERGENCY_STOP, Cmd.ENABLE, Cmd.GO_HOME,
          Cmd.SET_ZERO}
TICK_S = 50e-6     # the MKS ramp: 1 RPM every (256 - acc) ticks of 50 us (manual V1.0.9 §9.1)


def joint_config(name: str) -> JointConfig:
    for config in JOINTS:
        if config.name == name:
            return config
    raise KeyError(f"no joint {name!r} in robotic_arm.config.JOINTS")


def mks_acc(accel_dps2: float, gear_ratio: float) -> int:
    """The MKS `acc` whose ramp stays at or under `accel_dps2` at the joint, rounded down (gentler). 1 is the gentlest
    ramp the driver has; a cap below it gets 1 (wrist_roll's case, docs/sim.md)."""
    rpm_per_s = accel_dps2 / 6.0 / gear_ratio
    acc = math.floor(256.0 - 1.0 / (rpm_per_s * TICK_S) + 1e-9)
    return min(255, max(1, acc))


@dataclass(frozen=True)
class Session:
    """One joint's motion parameters for the session: what every 0xF5 to it carries, and where it may go."""

    joint: str
    speed_dps: float       # the move speed: the session cap, or the arm's saved limit where that is lower
    accel_dps2: float      # the session's acceleration cap
    acc: int               # its MKS ramp
    box: tuple[float, float]
    capped_by_arm: bool    # speed_dps is the arm's saved limit, below the session cap

    def limits(self) -> JointLimits:
        return JointLimits(min_deg=self.box[0], max_deg=self.box[1], max_speed_dps=self.speed_dps, max_acc=self.acc)

    def clamp(self, deg: float) -> float:
        return min(max(deg, self.box[0]), self.box[1])


def load_limits(path: Path = LIMITS) -> dict:
    with path.open("rb") as f:
        return tomllib.load(f)


def session(joint: str, arm: Arm | None = None, limits: dict | None = None) -> Session:
    """`joint`'s caps and safe box from `configs/limits.toml`, held to the arm's saved speed limit if `arm` is given."""
    limits = load_limits() if limits is None else limits
    table = limits["joint"] | limits["joint"].get(joint, {})
    box = limits.get("safe_box", {}).get(joint)
    if box is None:
        raise KeyError(f"{joint} has no [safe_box] entry in configs/limits.toml: it cannot be moved")
    lo, hi = (float(v) for v in box)
    if not lo < hi:
        raise ValueError(f"{joint}: safe box {box} is empty")
    speed = float(table["max_speed_deg_s"])
    capped = False
    if arm is not None:
        saved = arm.joints[joint].limits().max_speed_dps
        if saved < speed:
            speed, capped = saved, True
    accel = float(table["max_accel_deg_s2"])
    return Session(joint, speed, accel, mks_acc(accel, joint_config(joint).gear_ratio), (lo, hi), capped)


class GappedCAN(CANInterface):
    """A CANInterface that keeps TX_GAP_S between frames to one board, and in a dry run prints the motion frames."""

    def __init__(self, *args, echo: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.echo = echo
        self._last: dict[int, float] = {}

    def send(self, can_id: int, data: bytes) -> None:
        wait = self._last.get(can_id, -1.0) + TX_GAP_S - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        if self.echo and data and data[0] in MOTION:
            print(f"[dry run] {can_id:03X} {data.hex(' ').upper()}")
        super().send(can_id, data)
        self._last[can_id] = time.monotonic()


def find_port() -> str:
    """The CANable's serial port, found as the dashboard finds it."""
    from robotic_arm.dashboard.server import find_can_port

    return find_can_port()


@contextmanager
def connect(channel: str | None = None, interface: str = "slcan", dry_run: bool = False,
            start_deg: dict[str, float] | None = None) -> Iterator[Arm]:
    """The arm on its bus, checked homed, stopped with 0xF7 to every mapped board on Ctrl+C or any exception.

    Nothing moves unless the user homed all six joints in the dashboard and that homing still holds
    (robotic_arm's Arm.check_homing, against the homing record the dashboard writes): otherwise HomingError, before
    any motion. On the way out the encoders' last readings go back to the record (Arm.save_homing), so the dashboard
    started next keeps the homing.

    `dry_run`: simulated boards instead (robotic_arm.fake), each joint starting at `start_deg` (default 0), and every
    motion frame printed. They get a homing record of their own in a temporary folder: a dry run never reads or
    writes the user's. `channel`: the adapter (slcan: its serial port, found if None; socketcan: can0).
    """
    fake, scratch = None, None
    if dry_run:
        from robotic_arm.fake import FakeBoard, FakeBoards

        bus_name = f"simgap-dry-{time.monotonic_ns()}"
        fake = FakeBoards(bus_name, [FakeBoard(c.can_id, simulate=True, enabled=True)
                                     for c in JOINTS if c.can_id is not None])
        can = GappedCAN(bus_name, "virtual", bitrate=None, echo=True)
    else:
        if channel is None and interface == "slcan":
            channel = find_port()
        can = GappedCAN(channel, interface)
    try:
        if fake is not None:
            scratch = tempfile.TemporaryDirectory(prefix="simgap-dry-homing-")
            arm = Arm(can, homing_path=Path(scratch.name) / "homing.json")
            for name, deg in (start_deg or {}).items():
                joint = arm.joints[name]
                fake.boards[joint.config.can_id].position = joint.deg_to_counts(deg)
            _home_the_fakes(arm, fake)
        else:
            arm = Arm(can)
        arm.fake = fake   # the simulated boards of a dry run (None on the arm): tests read what they received
        arm.check_homing()   # HomingError, nothing moved, unless the user's homing holds
        try:
            yield arm
        except BaseException:
            stopped = arm.emergency_stop()
            print(f"emergency stop (0xF7) sent: {stopped}")
            raise
        finally:
            arm.save_homing()
    finally:
        can.close()
        if fake is not None:
            fake.close()
        if scratch is not None:
            scratch.cleanup()


def _home_the_fakes(arm: Arm, fake) -> None:
    """A dry run's homing record: every simulated board homed where it stands, as the dashboard's homing would
    leave a real one (its zero at the switch, so the joint reads its home angle there)."""
    from robotic_arm import homing

    at = time.strftime("%Y-%m-%dT%H:%M:%S")
    record = {}
    for c in JOINTS:
        board = fake.boards[c.can_id]
        record[c.name] = homing.Homed(c.can_id, c.sign, 0, board.position + board.encoder_offset, "dry run", at)
    homing.save(record, arm.homing_path)
