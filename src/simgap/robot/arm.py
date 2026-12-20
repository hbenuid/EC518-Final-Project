"""The real arm for experiments, over robotic_arm (the arm's driver, docs/project-log.md D9): the dashboard's limits, e-stop.

- **Limits, speed and ramp are the dashboard's** (our call, Dec 7): each joint's saved Min / Max, normal speed
  and board ramp (`acc`) in robotic_arm's arm_settings.json, as the dashboard shows and sets them. No move goes
  faster than the normal speed (below the saved Speed limit), trials included, and every 0xF5 carries the saved ramp
  exactly. A joint with no Min and Max saved, or with no ramp (acc 0), cannot be moved. Every command's speed and acc go in
  the trial's cmd.npz, so a sim replay uses what was really sent. `configs/limits.toml`'s caps are the sim's.
- **Poses** are checked in sim before a run, the table and the arm itself included (`simgap.record.safety`).
- **One program on the adapter.** `connect()` refuses (BusyError) while another program, robotic-arm's dashboard
  most likely, has the slcan adapter open: slcan does not lock the serial port, so two programs would each read part
  of the other's replies. The dashboard is closed for a run, and the recording window's STOP stands in for its stop.
- **Stopping.** `connect()` sends 0xF7 to every mapped board on Ctrl+C, the window's STOP, or any exception. Nothing here drives the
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
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from robotic_arm import Arm, CANInterface, JointLimits
from robotic_arm.config import JOINTS, JointConfig
from robotic_arm.motor_driver import Cmd

if TYPE_CHECKING:
    from robotic_arm.fake import FakeBoards

TX_GAP_S = 0.001   # the shortest gap between two frames to one board: robotic-arm's dashboard/bus.py measured it
MOTION = {Cmd.MOVE_TO_AXIS, Cmd.MOVE_RELATIVE_AXIS, Cmd.SPEED, Cmd.EMERGENCY_STOP, Cmd.ENABLE, Cmd.GO_HOME,
          Cmd.SET_ZERO}
TICK_S = 50e-6     # the MKS ramp: 1 RPM every (256 - acc) ticks of 50 us (manual V1.0.9 §9.1)


class BusArm(Arm):
    """robotic_arm's Arm as `connect` yields it, plus `fake`: a dry run's simulated boards (None on the real arm),
    whose received frames tests read."""

    fake: FakeBoards | None = None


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


def ramp_accel(acc: int, gear_ratio: float) -> float:
    """The joint's acceleration, deg/s^2, under MKS ramp `acc` (1-255): 1 RPM more at the motor every (256 - acc)
    ticks of 50 us. The inverse of mks_acc."""
    return 6.0 * gear_ratio / ((256 - acc) * TICK_S)


@dataclass(frozen=True)
class Session:
    """One joint's motion for the session, all from the dashboard's saved settings: where it may go, how fast, how
    steeply."""

    joint: str
    speed_dps: float       # every move's speed, and the fastest any goes: the saved normal speed (speed_dps), down to
                           # a whole motor RPM (the board takes whole RPM; rounding up would pass the saved speed)
    acc: int               # every move's MKS ramp: the saved one
    accel_dps2: float      # that ramp's acceleration at the joint
    box: tuple[float, float]   # the saved Min / Max

    def limits(self) -> JointLimits:
        return JointLimits(min_deg=self.box[0], max_deg=self.box[1], max_speed_dps=self.speed_dps, max_acc=self.acc)

    def clamp(self, deg: float) -> float:
        return min(max(deg, self.box[0]), self.box[1])


def session(joint: str, arm: Arm | None = None, settings=None) -> Session:
    """`joint`'s limits, speeds and ramp as the dashboard saved them: the arm's own settings if `arm` is given, else
    `settings`, else robotic_arm's arm_settings.json."""
    if arm is not None:
        saved = arm.joints[joint].settings
    else:
        from robotic_arm.settings import load

        saved = (load() if settings is None else settings).joint(joint)
    if saved is None:
        raise KeyError(f"{joint} has no saved settings: it cannot be moved")
    lo, hi = saved.limits_deg()
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError(f"{joint}: the dashboard has no Min and Max saved ({lo}, {hi}): it cannot be moved")
    if not 1 <= saved.acc <= 255:
        raise ValueError(f"{joint}: the saved ramp acc {saved.acc} is no ramp: set one on the dashboard")
    gear = joint_config(joint).gear_ratio
    rpm = math.floor(min(float(saved.speed_dps), float(saved.max_speed_dps)) / 6.0 / gear + 1e-9)
    if rpm < 1:
        raise ValueError(f"{joint}: the saved speed is under 1 RPM at the motor: it cannot be moved")
    return Session(joint, rpm * 6.0 * gear, int(saved.acc), ramp_accel(saved.acc, gear), (float(lo), float(hi)))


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


class BusyError(RuntimeError):
    """Another program has the CAN adapter open."""


def port_holders(device: str) -> list[str]:
    """The other programs that have the serial `device` open, as 'name (pid)', from lsof; empty if none, or if lsof
    cannot tell."""
    import os
    import subprocess

    try:
        out = subprocess.run(["lsof", "-F", "pc", device], check=False, capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    holders, pid = [], None
    for line in out.splitlines():
        if line.startswith("p"):
            pid = int(line[1:])
        elif line.startswith("c") and pid is not None and pid != os.getpid():
            holders.append(f"{line[1:]} ({pid})")
    return holders


def find_port() -> str:
    """The CANable's serial port, found as the dashboard finds it."""
    from robotic_arm.dashboard.server import find_can_port

    return find_can_port()


@contextmanager
def connect(channel: str | None = None, interface: str = "slcan", dry_run: bool = False,
            start_deg: dict[str, float] | None = None) -> Generator[BusArm]:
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
        if interface == "slcan":
            if channel is None:
                channel = find_port()
            holders = port_holders(channel)
            if holders:
                raise BusyError(f"the CAN adapter {channel} is open in another program ({', '.join(holders)}): close "
                                "robotic-arm's dashboard first. Only one program may use the adapter (slcan does "
                                "not lock it, so two would garble each other's frames). Nothing moved.")
        can = GappedCAN(channel, interface)
    try:
        if fake is not None:
            scratch = tempfile.TemporaryDirectory(prefix="simgap-dry-homing-")
            arm = BusArm(can, homing_path=Path(scratch.name) / "homing.json")
            for name, deg in (start_deg or {}).items():
                joint = arm.joints[name]
                if joint.config.can_id is None:
                    raise ValueError(f"{name} has no board on the bus: no start angle to give it")
                fake.boards[joint.config.can_id].position = joint.deg_to_counts(deg)
            _home_the_fakes(arm, fake)
        else:
            arm = BusArm(can)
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


def _home_the_fakes(arm: Arm, fake: FakeBoards) -> None:
    """A dry run's homing record: every simulated board homed where it stands, as the dashboard's homing would
    leave a real one (its zero at the switch, so the joint reads its home angle there)."""
    from robotic_arm import homing

    at = time.strftime("%Y-%m-%dT%H:%M:%S")
    record = {}
    for c in JOINTS:
        if c.can_id is None:   # no board on the bus, as FakeBoards was built
            continue
        board = fake.boards[c.can_id]
        record[c.name] = homing.Homed(c.can_id, c.sign, 0, board.position + board.encoder_offset, "dry run", at)
    homing.save(record, arm.homing_path)
