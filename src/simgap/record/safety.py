"""Every pose a run will put the real arm in, checked in sim before anything moves.

Our rules (Dec 7): the arm never hits itself or the table, and never passes the limits, speed or ramp saved on
robotic-arm's dashboard. A run is a **route**: from where the arm stands, moves into position (one joint at a time)
and trials (one joint stepping or streaming), then back to where it started. `route()`
lays it out in the order the recorder runs it, and `Checker` checks every pose along it, every STEP_DEG:

- inside the dashboard's saved Min / Max (robotic_arm also checks every move against them)
- on a trial, the driven joints inside the URDF's range too, so the sim can replay them (E1's q_sim). Not the
  wrist's: wrist_roll's 0 is URDF 178.9, past the URDF's +-166 placeholder (docs/project-log.md R5); the replay lifts the
  ranges.
- the arm holds itself: each motor's gravity load within HOLD_MARGIN (80 %) of its torque cap. On a move into position,
  within what it held where the run started (plus 1 %), if that was more: the preset needs 82 % of the shoulder's.
- clear of the table and of itself (`simgap.sim.clearance`): 5 cm and 1 cm, with every moving driven joint 10 deg
  either side too, since the real arm stands a few degrees from the model; a moving wrist joint gets its 10 deg along
  its own path

When the joints of a move into position can go in more than one order, the first order whose every pose passes is
used. A trial that moves several joints at once (a Motion) cannot be checked along one path, since each joint keeps
its own time: its whole box is checked instead (`Checker.region`), every pose in it held and inside the limits, and
every pose up to 10 deg past it clear. Up to three joints, on a grid every REGION_STEP_DEG; with more (the every-joint
set, six) a grid is out of reach, so every corner and REGION_SAMPLES seeded random poses. A route with any problem is
refused whole: nothing moves.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import mujoco
import numpy as np

from simgap.record.trajectories import Motion, Trial
from simgap.robot.arm import Session
from simgap.sim import constants as C
from simgap.sim import scene
from simgap.sim.clearance import FLOOR_M, SLACK_DEG, Clearance, Reading, lowest

STEP_DEG = 5.0      # poses checked along every move and trial at least this often (the 10 deg slack covers between)
REGION_STEP_DEG = 5.0   # a box's grid
MOVE_MIN_DEG = 0.05     # a joint this close to where it should be is not moved (encoder rounding)
REGION_SAMPLES = 1500   # random poses in a box of more than three joints, besides its corners
LOAD_TOLERANCE = 0.01   # a move into position may load a motor this much more than the run's start did: coming back
                        # to the same pose must pass, and the angles read there differ from it by encoder rounding
ARM_JOINTS = C.DRIVEN + C.WRIST


@dataclass(frozen=True)
class Move:
    """Bring `joint` from where it stands in `pose` (the whole arm, arm degrees) to `to_deg`."""

    joint: str
    pose: dict[str, float]
    to_deg: float

    @property
    def name(self) -> str:
        return f"move {self.joint} {self.pose[self.joint]:.1f} -> {self.to_deg:.1f}"


@dataclass(frozen=True)
class Run:
    """Record `trial`, the arm standing at `pose` (its joint at the trajectory's start)."""

    trial: Trial
    pose: dict[str, float]

    @property
    def name(self) -> str:
        return self.trial.name


@dataclass
class Checked:
    """A route and what checking it found: the problems (empty when it may run) and each step's closest approach."""

    steps: list[Move | Run]
    problems: list[str] = field(default_factory=list)
    closest: dict[int, Reading] = field(default_factory=dict)   # step index -> its worst reading
    load: dict[int, float] = field(default_factory=dict)        # step index -> its highest load share


class Checker:
    """Checks poses in the arm's sim: limits, URDF range, load and clearance. Poses are the arm's degrees by joint
    (as the dashboard shows them), mapped to the URDF through the dashboard's saved map."""

    def __init__(self, sessions: Mapping[str, Session], settings=None, step_deg: float = STEP_DEG,
                 moving: Sequence[str] | None = None):
        """moving: the joints the routes checked here may move (default: the driven ones among `sessions`)."""
        from robotic_arm.settings import load

        self.sessions = sessions
        self.settings = load() if settings is None else settings
        self.step_deg = step_deg
        self.moving = tuple(j for j in sessions if j in C.DRIVEN) if moving is None else tuple(moving)
        self.clearance = Clearance(moving=self.moving)
        self.floor_m = FLOOR_M    # the table margin `pose` and `sweep` hold to (the policy loop's way back: less)
        self.model = scene.arm("all").compile()
        self.data = mujoco.MjData(self.model)
        self.motors = [j for j in C.JOINTS]
        self.dofs = [self.model.joint(j).dofadr[0] for j in self.motors]
        self.caps = np.array([C.TORQUE_CAP[j] for j in self.motors])
        self._cache: dict[tuple, tuple[str | None, Reading, float]] = {}
        self._regions: dict[tuple, tuple[list[str], Reading, float]] = {}

    def urdf(self, pose: Mapping[str, float]) -> dict[str, float]:
        """URDF radians of an arm pose; a joint not given stands at its 0 (its preset)."""
        return {j: math.radians(self.settings.joint(j).to_urdf(pose.get(j, 0.0))) for j in ARM_JOINTS}

    def load_share(self, pose: Mapping[str, float]) -> float:
        """The largest share of a motor's torque cap that holding `pose` still takes."""
        d = self.data
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        for j, angle in self.urdf(pose).items():
            d.joint(j).qpos[0] = angle
        for follower, (leader, ratio) in C.MIMIC.items():
            d.joint(follower).qpos[0] = ratio * d.joint(leader).qpos[0]
        mujoco.mj_forward(self.model, d)
        return float(np.max(np.abs(d.qfrc_bias[self.dofs]) / self.caps))

    def pose(self, pose: Mapping[str, float], on_trial: bool, load_cap: float) -> tuple[str | None, Reading, float]:
        """(the problem, or None; the closest approach; the load share) for one pose."""
        key = (tuple(round(pose.get(j, 0.0), 2) for j in ARM_JOINTS), on_trial, round(load_cap, 4),
               self.floor_m)
        if key in self._cache:
            return self._cache[key]
        problems = []
        for j, s in self.sessions.items():
            deg = pose.get(j, 0.0)
            if not s.box[0] - 1e-6 <= deg <= s.box[1] + 1e-6:
                problems.append(f"{j} {deg:.1f} is outside the dashboard's limits {s.box}")
            if on_trial and j in C.DRIVEN:
                lo, hi = (math.degrees(v) for v in self.model.joint(j).range)
                urdf = self.settings.joint(j).to_urdf(deg)
                if not lo - 1e-6 <= urdf <= hi + 1e-6:
                    problems.append(f"{j} {deg:.1f} (URDF {urdf:.1f}) is outside the URDF's {lo:.0f}..{hi:.0f}")
        share = self.load_share(pose)
        if share > load_cap + 1e-9:
            problems.append(f"needs {share:.0%} of a motor's torque (at most {load_cap:.0%})")
        reading = self.clearance.worst(self.urdf(pose))
        if (p := reading.problem(self.floor_m)) is not None:
            problems.append(p)
        out = ("; ".join(problems) or None, reading, share)
        self._cache[key] = out
        return out

    def sweep(self, pose: Mapping[str, float], joint: str, lo: float, hi: float, on_trial: bool,
              load_cap: float) -> tuple[list[str], Reading, float]:
        """Every pose with `joint` from lo to hi (the rest as in `pose`): the problems, the closest approach, the
        highest load share. A wrist joint, which gets no slack of its own, is also checked for clearance
        SLACK_DEG past each end."""
        n = max(1, math.ceil(abs(hi - lo) / self.step_deg))
        problems, readings, shares = [], [], []
        for deg in np.linspace(lo, hi, n + 1):
            at = dict(pose) | {joint: float(deg)}
            problem, reading, share = self.pose(at, on_trial, load_cap)
            readings.append(reading)
            shares.append(share)
            if problem is not None:
                problems.append(f"{joint} at {deg:.1f} ({_pose_text(at)}): {problem}")
        if joint not in C.DRIVEN:
            sign = 1.0 if hi >= lo else -1.0
            for deg in np.linspace(0.0, SLACK_DEG, 3)[1:]:
                for end in (lo - sign * deg, hi + sign * deg):
                    at = dict(pose) | {joint: float(end)}
                    reading = self.clearance.worst(self.urdf(at))
                    readings.append(reading)
                    if (p := reading.problem(self.floor_m)) is not None:
                        problems.append(f"{joint} at {end:.1f}, {SLACK_DEG:g} deg slack ({_pose_text(at)}): {p}")
        return problems, lowest(readings), max(shares)


    def region(self, box: Mapping[str, tuple[float, float]], pose: Mapping[str, float],
               slack_deg: float = SLACK_DEG) -> tuple[list[str], Reading, float]:
        """Every pose with the joints of `box` anywhere inside it (the rest as in `pose`): inside the dashboard's
        limits, the URDF's range and held, and clear with each of those joints up to `slack_deg` past the box. The
        problems (the first few), the closest approach, the highest load share."""
        key = (tuple((j, *box[j]) for j in box), tuple(round(pose.get(j, 0.0), 2) for j in ARM_JOINTS), slack_deg)
        if key in self._regions:
            return self._regions[key]
        joints = list(box)
        problems, worst, top = [], [], 0.0

        def grid(lo: float, hi: float) -> np.ndarray:
            return np.linspace(lo, hi, max(1, math.ceil((hi - lo) / REGION_STEP_DEG)) + 1)

        def poses(bounds: dict[str, tuple[float, float]]):
            """The grid, or with more than three joints every corner and REGION_SAMPLES seeded random poses."""
            if len(joints) <= 3:
                yield from itertools.product(*[grid(*bounds[j]) for j in joints])
                return
            yield from itertools.product(*[bounds[j] for j in joints])
            rng = np.random.default_rng(0)
            lo, hi = np.array([bounds[j][0] for j in joints]), np.array([bounds[j][1] for j in joints])
            yield from (lo + (hi - lo) * rng.random(len(joints)) for _ in range(REGION_SAMPLES))

        for degs in poses({j: tuple(box[j]) for j in joints}):
            at = dict(pose) | dict(zip(joints, (float(d) for d in degs), strict=True))
            for j in joints:
                s = self.sessions[j]
                lo, hi = (math.degrees(v) for v in self.model.joint(j).range)
                urdf = self.settings.joint(j).to_urdf(at[j])
                in_urdf = j not in C.DRIVEN or lo - 1e-6 <= urdf <= hi + 1e-6
                if not (s.box[0] <= at[j] <= s.box[1] and in_urdf):
                    problems.append(f"{j} {at[j]:.1f} is outside the dashboard's limits or the URDF's range")
            share = self.load_share(at)
            top = max(top, share)
            if share > C.HOLD_MARGIN + 1e-9:
                problems.append(f"{_pose_text(at)}: needs {share:.0%} of a motor's torque")
        for degs in poses({j: (box[j][0] - slack_deg, box[j][1] + slack_deg) for j in joints}):
            at = dict(pose) | dict(zip(joints, (float(d) for d in degs), strict=True))
            r = self.clearance.measure(self.urdf(at))
            worst.append(r)
            if (p := r.problem()) is not None:
                problems.append(f"{_pose_text(at)}: {p}")
        out = (problems[:8] + ([f"... and {len(problems) - 8} more"] if len(problems) > 8 else []), lowest(worst), top)
        self._regions[key] = out
        return out


def _pose_text(pose: Mapping[str, float]) -> str:
    return ", ".join(f"{j} {pose.get(j, 0.0):.1f}" for j in C.DRIVEN)


def _go(pose: dict[str, float], targets: Mapping[str, float], checker: Checker, load_cap: float, out: Checked,
        orders: Iterable[Sequence[str]] | None = None) -> None:
    """Moves of one joint at a time from `pose` to `targets`, in the first order whose every pose passes (else the
    first order tried, its problems said), appended to `out`; `pose` ends at the targets. orders: the joint orders to
    try, in turn (joints with nothing to do are left out); default: every permutation of `targets`."""
    for j, d in targets.items():
        if abs(pose[j] - d) <= MOVE_MIN_DEG:
            pose[j] = d   # there already, within the encoder's rounding
    targets = {j: d for j, d in targets.items() if pose[j] != d}
    if not targets:
        return
    if orders is None:
        orders = itertools.permutations(targets)
    tried, seen = None, set()
    for order in orders:
        order = tuple(j for j in order if j in targets)
        if order in seen or set(order) != set(targets):
            continue
        seen.add(order)
        at, results = dict(pose), []
        for j in order:
            results.append(checker.sweep(at, j, at[j], targets[j], False, load_cap))
            at[j] = targets[j]
        if tried is None:
            tried = (order, results)
        if not any(r[0] for r in results):
            tried = (order, results)
            break
    if tried is None:
        raise ValueError(f"no order given moves every joint of {sorted(targets)}")
    order, results = tried
    for j, (problems, reading, share) in zip(order, results, strict=True):
        out.steps.append(Move(j, dict(pose), targets[j]))
        out.closest[len(out.steps) - 1], out.load[len(out.steps) - 1] = reading, share
        out.problems += [f"{out.steps[-1].name}: {p}" for p in problems]
        pose[j] = targets[j]


def moves(start: Mapping[str, float], goal: Mapping[str, float], checker: Checker, load_cap: float,
          orders: Iterable[Sequence[str]] | None = None) -> Checked:
    """One-joint moves from `start` to `goal` (arm degrees; a joint not given at 0), checked as a route's moves into
    position are: in the first of `orders` whose every pose passes. The policy loop comes back to where its run
    started this way (simgap.record.policy)."""
    pose = {j: float(start.get(j, 0.0)) for j in ARM_JOINTS}
    out = Checked([])
    _go(pose, {j: float(goal.get(j, 0.0)) for j in checker.sessions}, checker, load_cap, out, orders)
    return out


def route(trials: Sequence[Trial], start: Mapping[str, float], checker: Checker, back: bool = True) -> Checked:
    """The route that records `trials` from the arm standing at `start` (arm degrees; every arm joint not given at
    0), checked. Each trial's hold and start are reached by moves of one joint at a time, in the first order that
    passes; with `back`, the arm returns to `start` at the end. Problems mean nothing may move."""
    pose = {j: float(start.get(j, 0.0)) for j in ARM_JOINTS}
    load_cap = max(C.HOLD_MARGIN, checker.load_share(pose) + LOAD_TOLERANCE)
    out = Checked([])

    def go(targets: dict[str, float]) -> None:
        _go(pose, targets, checker, load_cap, out)

    for trial in trials:
        traj = trial.trajectory
        if isinstance(traj, Motion):
            go(dict(trial.hold) | traj.start)
            out.steps.append(Run(trial, dict(pose)))
            i = len(out.steps) - 1
            problems, reading, share = checker.region(traj.box, pose)
            out.closest[i], out.load[i] = reading, share
            out.problems += [f"{trial.name}: {p}" for p in problems]
            continue
        targets = dict(trial.hold)
        if traj.start_deg is not None:
            targets[traj.joint] = traj.start_deg
        go(targets)
        out.steps.append(Run(trial, dict(pose)))
        i = len(out.steps) - 1
        lo, hi = traj.extent() if len(traj.targets_deg) or traj.start_deg is not None else (pose[traj.joint],) * 2
        problems, reading, share = checker.sweep(pose, traj.joint, lo, hi, True, C.HOLD_MARGIN)
        out.closest[i], out.load[i] = reading, share
        out.problems += [f"{trial.name}: {p}" for p in problems]
        if len(traj.targets_deg) and abs(traj.targets_deg[-1] - pose[traj.joint]) > 1e-9:
            out.problems.append(f"{trial.name}: ends at {traj.targets_deg[-1]:.1f}, not where it started")
    if back:
        go({j: float(start.get(j, 0.0)) for j in checker.sessions})
    return out
