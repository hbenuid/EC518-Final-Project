"""The live policy loop (PLAN.md P4, D12): a trained ArmReachPoseDash policy drives the real arm.

The recording window for it (`simgap.record.window`) is the usual way: it shows the arm as the encoders, OptiTrack
and the sim preview see it, with a STOP. These are the same steps from a terminal:

    uv run python -m simgap.record.policy preview --checkpoint runs/posedash_v4b_dr_s0/model_799.pt \
        --targets configs/pose_targets.toml --run test-03
    uv run python -m simgap.record.policy run --checkpoint runs/posedash_v4b_dr_s0/model_799.pt \
        --targets configs/pose_targets.toml --run train-1 --session data/2026-12-08_e2 --method dr --dry-run

Every POLICY_DT (20 ms) the loop:
1. reads the six encoders (one batched 0x31) and maps them to URDF radians through the dashboard's saved map
   (robotic_arm's `JointSettings.to_urdf`: offset + direction x arm degrees, never a hard-coded sign);
2. builds the sim's "policy" observation in the env's order (`observation`): joint_pos, joint_vel (a low-passed
   finite difference, `VelocityFilter`: the sim gives the true one), tip_to_target, target, target_rot,
   rot_to_target, last_action (the raw policy action). The tip comes from the angles a physics substep back
   (q - qd x 2 ms), as the env's does: MuJoCo computes the tip before it integrates the step;
3. asks the policy for its action, each joint's speed as a share of its dashboard speed, as often as the policy's task
   does (`tasks.decide_every`: every 0.1 s for ArmReachPoseDash10, which the DR policy v4b was trained in, holding the
   action in between), and moves each joint's target by action x speed x 20 ms inside `tasks.dash_bounds()`
   (`SpeedTargets`, the twin of `components.VelocityTargets`; the targets start at the encoders' angles, and an
   action under the dead zone, 0.2, holds still);
4. sends each joint whose target moved (0xF5) at the dashboard's saved speed and ramp, inside its Min / Max.

Safety (PLAN.md D12, AGENTS.md):
- **Before anything moves**, the same policy runs in sim (`preview`: nominal ArmReachPoseDash, `PreviewSim`) from
  where the arm stands through the same targets, and every pose of it is checked (`check_preview`, as
  simgap.record.safety checks a route): the dashboard's limits, the torque, 5 cm off the table, 1 cm between parts,
  the driven joints 10 deg either side too. The way back is checked too (`way_back`). One failure and nothing moves.
- **The way back** (the user's call, Dec 8): after its targets, each joint goes back to where the run started (the
  preset), one at a time, at the dashboard's speed and ramp, as E1's moves into position do, not by the policy. It is
  checked from where the preview ends before anything moves, and again from where the arm really stops before it
  moves back (`come_back`); if that fails, nothing moves and the arm is brought back from the dashboard.
- **While it runs**, how far the arm is off the preview's path is measured every step and logged (`stray_deg`), but
  it stops nothing (the user's call, Dec 8: where the sim arm is must not stop a recording run; train-2 had stopped
  65 s in with the elbow 10 deg off a path the real arm took half a second sooner). `drive(track_deg=...)` still stops
  a run (0xF7 to every board, `Strayed`) past that many degrees, for a caller that asks. The real arm may lag the sim,
  so its pose is compared with every preview pose from LAG_S before to LEAD_S after the same moment, and the closest
  counts (`Preview.match`). Without the stop, nothing keeps the arm within the check's 10 deg slack of the poses checked.
- The recorder's silent-board stop (0.25 s) holds, and the window adds the OptiTrack guard (simgap.record.guard).

Targets and time are wall-clock: each target is held `hold_s` seconds of real time, and the preview is matched by the
seconds since the loop started. The loop's real rate is logged (`PolicyLog.t_ns`).
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import math
import os
import re
import shutil
import threading
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import mujoco
import numpy as np

from simgap.record import recorder, safety
from simgap.sim import actuator, clearance, scene, tasks
from simgap.sim import constants as C

if TYPE_CHECKING:
    from simgap.robot.arm import Session

REPO = Path(__file__).resolve().parents[3]
POLICY_ENV = "ArmReachPoseDash"
JOINTS = tasks.POSE_JOINTS            # the policy's joints, in its observation's and action's order
P = C.ATTACHMENT_PREFIX
HOLD_S = 14.0       # each target's default hold: ArmReachPoseDash's moves take up to 12 s (simgap.sim.evaluate)
TRACK_DEG = 10.0    # off the preview's path past this, a joint is outside the check's slack: shown, stops nothing
LAG_S = 2.0         # the real arm may be this far behind the preview ...
LEAD_S = 0.5        # ... or this far ahead, and still be on its path
VEL_TAU = 0.03      # s, the encoder velocity's low-pass: about 1.5 policy steps
# The load a run may reach, over what holding its start takes (HOLD_MARGIN at least). The user's call, Dec 8: from the
# preset (82 % of the shoulder's cap), the DR policy's way back to it peaks at 84-86 % (posedash_dr_s2, P3's runs),
# so a policy run may go 4 % over its start, against E1's 1 % (safety.LOAD_TOLERANCE): 86.4 % from the preset. A
# group's runs (the recording window's "all train", "all test") are capped from the preset, where the group starts,
# not from the last pose of the run before (the user's call, Dec 8): a chained run starting from a light pose would
# otherwise get less than a run from the preset.
LOAD_TOLERANCE = 0.04
CMD_TIMEOUT_S = 0.05   # how long a step waits for the boards to accept its 0xF5s (robotic_arm's default is 1 s)
DRY_BANK = 64       # bank poses dry runs draw targets from (the whole bank takes minutes to build)
SPLITS = ("train", "test", "none")   # "none": a bank target, for dry runs and previews only
OBS_SIZE = 36       # the policy's observation: 6 + 6 + 3 + 3 + 6 + 6 + 6


# ---- targets ------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Target:
    """A pose target: where the tip site should be and how it should face, in the arm's base frame (the sim's world)."""

    name: str
    pos: tuple[float, float, float]                  # m
    quat: tuple[float, float, float, float]          # w x y z, the tip site's orientation
    hold_s: float = HOLD_S
    split: str = "none"
    q: tuple[float, ...] | None = None               # URDF rad of JOINTS: the pose it came from, if given as one
    run: str = ""                                    # the run it belongs to (configs/pose_targets.toml)


def _vec3(values) -> tuple[float, float, float]:
    """A position's three numbers, as floats (ValueError if there are not three)."""
    x, y, z = map(float, values)
    return x, y, z


def _quat(values) -> tuple[float, float, float, float]:
    """A quaternion's four numbers (w x y z), as floats (ValueError if there are not four)."""
    w, x, y, z = map(float, values)
    return w, x, y, z


class Kinematics:
    """The policy's arm (`scene.arm("all")` with ArmReachPoseDash's ranges), posed by URDF angle: the tip's pose."""

    def __init__(self):
        self.model = scene.arm(tasks.POSE_VARIANT, ranges=tasks.dash_ranges()).compile()
        self.data = mujoco.MjData(self.model)
        self.qadr = [int(self.model.joint(j).qposadr[0]) for j in JOINTS]
        self.site = int(self.model.site(scene.TIP_SITE).id)

    def tip(self, q) -> tuple[np.ndarray, np.ndarray]:
        """The tip site's position (3) and its rotation matrix, row-major (9), with JOINTS at `q` (the jaws at 0)."""
        d = self.data
        d.qpos[:] = 0.0
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, d)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].copy()

    def target(self, name: str, q, hold_s: float = HOLD_S, split: str = "none", run: str = "") -> Target:
        pos, mat = self.tip(q)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, mat)
        return Target(name, _vec3(pos), _quat(quat), float(hold_s), split, tuple(map(float, q)), run)


def load_targets(path: Path, split: str | None = None, only: str | None = None, run: str | None = None) -> list[Target]:
    """The targets of a TOML file (P3 writes configs/pose_targets.toml), in its order: `[[target]]` tables, each a
    `name`, a `split` (train / test), an optional `run`, and either `q` (URDF rad of JOINTS, as
    `tasks.pose_dash_bank` holds them) or `pos` (m) and `quat` (w x y z). An optional top-level `hold_s` is every
    target's hold unless one gives its own. `split`, `only`, `run`: keep that split, the names containing `only`,
    that run."""
    with Path(path).open("rb") as f:
        cfg = tomllib.load(f)
    default_hold = float(cfg.get("hold_s", HOLD_S))
    kin, out = None, []
    for t in cfg.get("target", []):
        if t.get("split", "none") not in SPLITS:
            raise ValueError(f"{t['name']}: split must be one of {SPLITS}")
        hold = float(t.get("hold_s", default_hold))
        if "q" in t:
            if len(t["q"]) != len(JOINTS):
                raise ValueError(f"{t['name']}: q needs {len(JOINTS)} angles ({', '.join(JOINTS)})")
            kin = kin or Kinematics()
            target = kin.target(t["name"], t["q"], hold, t.get("split", "none"), t.get("run", ""))
        else:
            target = Target(t["name"], _vec3(t["pos"]), _quat(t["quat"]), hold, t.get("split", "none"),
                            run=t.get("run", ""))
        out.append(target)
    out = [t for t in out if (split is None or t.split == split) and (only is None or only in t.name)
           and (run is None or t.run == run)]
    if not out:
        raise ValueError(f"no targets in {path}" + (f" with split {split}" if split else "")
                         + (f" named *{only}*" if only else "") + (f" in run {run}" if run else ""))
    return out


def runs(path: Path) -> list[str]:
    """The runs a targets file names, in its order."""
    with Path(path).open("rb") as f:
        cfg = tomllib.load(f)
    return list(dict.fromkeys(t["run"] for t in cfg.get("target", []) if t.get("run")))


def bank_targets(n: int, seed: int = 1, hold_s: float = HOLD_S) -> list[Target]:
    """`n` targets drawn from ArmReachPoseDash's own bank (holdable, clear): for dry runs and previews before P3's
    split exists. Their split is "none", and a real run refuses them."""
    poses, _, _ = tasks.pose_dash_bank(DRY_BANK)   # the first DRY_BANK of the env's bank: the same seed, the same draws
    rng = np.random.default_rng(seed)
    kin = Kinematics()
    return [kin.target(f"bank-{i:04d}", poses[i], hold_s) for i in rng.choice(len(poses), n, replace=False)]


# ---- the observation and the action, as the sim makes them --------------------------------------------------------


def observation(q, qd, tip_pos, tip_mat, target: Target, last_action) -> np.ndarray:
    """ArmReachPoseDash's "policy" observation (36), in its order: joint_pos (6), joint_vel (6), tip_to_target (3),
    target (3), target_rot (6), rot_to_target (6), last_action (6). The rotations are the env's own functions."""
    import torch

    f = {"tip": torch.as_tensor(np.asarray(tip_mat, float).reshape(1, 9)),
         "target": torch.as_tensor(np.asarray(target.quat, float).reshape(1, 4))}
    target_rot = tasks._rot6d(f, key="target")[0].numpy()
    rot_to_target = tasks._rot_error6d(f, a="target", b="tip")[0].numpy()
    pos = np.asarray(target.pos, float)
    return np.concatenate([q, qd, pos - tip_pos, pos, target_rot, rot_to_target, last_action]).astype(np.float32)


class SpeedTargets:
    """Policy action -> joint targets, as `components.VelocityTargets` makes them: the action, clipped to [-1, 1], is
    each joint's speed as a share of its dashboard speed (`actuator.session_caps`), an action under `deadzone`
    (`tasks.DASH_DEADZONE`) in absolute value counts as 0 (larger ones pass unchanged), and the target moves
    action x speed every physics substep, clipped to `tasks.dash_bounds()`. It starts at the measured angles.
    moving: only these joints move; the others' speed is 0, so they hold (a first run on the arm moves one joint,
    AGENTS.md). None: all."""

    def __init__(self, start_q, low=None, high=None, speed=None, moving: Sequence[str] | None = None,
                 deadzone: float = tasks.DASH_DEADZONE):
        if low is None or high is None:
            low, high = tasks.dash_bounds()
        self.low, self.high = np.asarray(low, float), np.asarray(high, float)
        self.speed = actuator.session_caps(joints=JOINTS).speed if speed is None else np.asarray(speed, float)
        self.target = np.asarray(start_q, float).copy()
        self.mask = np.array([1.0 if moving is None or j in moving else 0.0 for j in JOINTS])
        self.deadzone = float(deadzone)

    def substep(self, action, dt: float = C.TIMESTEP) -> np.ndarray:
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        a = np.where(np.abs(a) < self.deadzone, 0.0, a) * self.mask
        self.target = np.minimum(np.maximum(self.target + a * self.speed * dt, self.low), self.high)
        return self.target.copy()

    def __call__(self, action) -> np.ndarray:
        """One policy step with the action held, substep by substep as the sim integrates it: the target after."""
        for _ in range(round(C.POLICY_DT / C.TIMESTEP)):
            self.substep(action)
        return self.target.copy()


class VelocityFilter:
    """Joint velocity from encoder angles: the finite difference over the readings' own times, low-passed (time
    constant `tau`). Zero at the first reading, as the sim's is at a reset."""

    def __init__(self, tau: float = VEL_TAU):
        self.tau = tau
        self.q: np.ndarray | None = None
        self.t = 0.0
        self.v: np.ndarray | None = None

    def __call__(self, q, t_s: float) -> np.ndarray:
        q = np.asarray(q, float)
        if self.q is None or self.v is None:   # the first reading (q and v are set together)
            self.v = np.zeros_like(q)
        elif t_s > self.t:
            dt = t_s - self.t
            beta = 1.0 - math.exp(-dt / self.tau)
            self.v = self.v + beta * ((q - self.q) / dt - self.v)
        self.q, self.t = q, t_s
        return self.v.copy()


def trained_env(checkpoint: Path | None) -> str:
    """The task a checkpoint was trained in, from its run's log (runs/<run>.log, the trainer's --env=), else
    POLICY_ENV."""
    if checkpoint is None:
        return POLICY_ENV
    log = Path(checkpoint).resolve().parent.with_suffix(".log")
    if log.exists():
        import re

        with log.open(errors="replace") as f:
            found = re.search(r"--env=(\S+)", f.read(4096))
        if found:
            return found.group(1)
    return POLICY_ENV


class Decides(Protocol):
    """What the loop needs of a policy (a `Policy`, or a test's stand-in): an action for an observation, and what to
    write down about it. Its `every`, if it has one, is read with getattr (1 if not)."""

    def __call__(self, obs: np.ndarray) -> np.ndarray: ...

    def describe(self) -> dict: ...


class Policy:
    """A trained checkpoint's mean action (its observation normalisation inside), one observation at a time.
    checkpoint None: an untrained policy of the right shapes, for dry runs before training ends.

    `every`: the policy steps (POLICY_DT) each of its actions is held, from the task it was trained in
    (`tasks.decide_every`): 5 for ArmReachPoseDash10, which decides every 0.1 s; 1 otherwise."""

    def __init__(self, checkpoint: Path | None, device: str = "cpu", env_id: str = POLICY_ENV):
        from mujoco_playground._src.rl.rsl_rl import checkpoint as checkpoints

        from simgap.sim import evaluate

        wrapped, ppo = evaluate.runner(env_id, nworld=1, device=device, bank_size=16)   # the net needs no bank
        if checkpoint is not None:
            ppo.load(checkpoints.read_checkpoint(str(checkpoint)), map_location=device)
        self.model = ppo.get_inference_policy(device=device)
        wrapped.close()
        self.checkpoint = None if checkpoint is None else Path(checkpoint)
        self.device = device
        self.trained_in = trained_env(checkpoint)
        _, self.every = tasks.decide_every(self.trained_in)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        import torch
        from tensordict import TensorDict

        with torch.inference_mode():
            td = TensorDict({"policy": torch.as_tensor(obs, dtype=torch.float32, device=self.device)[None]},
                            batch_size=[1])
            return self.model(td)[0].cpu().numpy().astype(float)

    def describe(self) -> dict:
        rate = {"trained_in": self.trained_in, "decides_every_s": round(self.every * C.POLICY_DT, 4)}
        if self.checkpoint is None:
            return {"checkpoint": None, "note": "untrained (dry run)", **rate}
        return {"checkpoint": str(self.checkpoint), "sha256": hashlib.sha256(self.checkpoint.read_bytes()).hexdigest(),
                **rate}


# ---- the preview: the same policy in sim ---------------------------------------------------------------------------


class PreviewSim:
    """Nominal ArmReachPoseDash's physics in plain MuJoCo: the env's scene (`tasks._base_scene` with the arm attached
    under "arm/", the dashboard's ranges), and every physics substep the driver's ramp (`actuator.Ramp`, the twin of
    `components.RampCommands`) feeding the position motors, as the env's command path does. The jaw is held at 0."""

    def __init__(self):
        spec = tasks._base_scene(target=True, target_axes=True)
        spec.attach(scene.arm(tasks.POSE_VARIANT, ranges=tasks.dash_ranges()), prefix=P, frame=spec.worldbody.add_frame())
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.qadr = [int(m.joint(P + j).qposadr[0]) for j in JOINTS]
        self.dofadr = [int(m.joint(P + j).dofadr[0]) for j in JOINTS]
        self.act = [int(m.actuator(P + j).id) for j in JOINTS]
        self.site = int(m.site(P + scene.TIP_SITE).id)
        self.caps = actuator.session_caps(joints=JOINTS)
        self.feedforward = np.array([C.KD[j] / C.KP[j] for j in JOINTS])
        self.substeps = round(C.POLICY_DT / C.TIMESTEP)
        self.ramp: actuator.Ramp | None = None

    def reset(self, q) -> None:
        """At rest at `q` (URDF rad of JOINTS), every other joint at 0, the ramp starting there."""
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[self.qadr] = q
        d.ctrl[self.act] = q
        mujoco.mj_forward(self.model, d)
        self.ramp = actuator.Ramp(np.asarray(q, float), self.caps)

    def step(self, action, targets: SpeedTargets) -> np.ndarray:
        """One policy step of `action`: every substep the targets move (`targets`), the ramp follows them and the
        physics steps, in the env's order. The targets after."""
        d = self.data
        ramp = self.ramp
        if ramp is None:
            raise RuntimeError("reset() puts the arm somewhere before it steps")
        for _ in range(self.substeps):
            goal = targets.substep(action)
            pos, vel = ramp.step(goal, C.TIMESTEP)
            d.ctrl[self.act] = pos + self.feedforward * vel
            mujoco.mj_step(self.model, d)
        return targets.target.copy()

    @property
    def q(self) -> np.ndarray:
        return self.data.qpos[self.qadr].copy()

    @property
    def qd(self) -> np.ndarray:
        return self.data.qvel[self.dofadr].copy()

    def tip(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].copy()


@dataclass
class Preview:
    """The policy's run in sim, one row per policy step, row 0 the start: the time (s from the start), the joints
    (URDF rad), the target active, and for rows 1.. the action that led there and the joint targets after it."""

    targets: list[Target]
    t: np.ndarray             # (n + 1,)
    q: np.ndarray             # (n + 1, 6)
    segment: np.ndarray       # (n + 1,) the index of the target active
    action: np.ndarray        # (n + 1, 6), row 0 zeros
    goal: np.ndarray          # (n + 1, 6), row 0 the start
    tip: np.ndarray           # (n + 1, 3)
    moving: tuple[str, ...] | None = None   # the joints the policy moves (`SpeedTargets`); None: all

    @property
    def total_s(self) -> float:
        return float(self.t[-1])

    def match(self, q, at_s: float, lag_s: float = LAG_S, lead_s: float = LEAD_S) -> tuple[int, np.ndarray]:
        """The preview row closest to joint angles `q` (URDF rad) among those from `at_s - lag_s` to `at_s + lead_s`,
        by the largest joint difference, and each joint's difference there, in degrees."""
        lo, hi = np.searchsorted(self.t, [at_s - lag_s, at_s + lead_s], side="left")
        lo, hi = min(lo, len(self.t) - 1), max(min(hi, len(self.t)), min(lo, len(self.t) - 1) + 1)
        diff = np.degrees(np.abs(self.q[lo:hi] - np.asarray(q)[None]))
        best = int(np.argmin(diff.max(axis=1)))
        return lo + best, diff[best]

    def at(self, t_s: float) -> int:
        """The row at `t_s` seconds."""
        return int(min(max(round(t_s / C.POLICY_DT), 0), len(self.t) - 1))

    def save(self, path: Path) -> None:
        np.savez(path, t_s=self.t, q_urdf=self.q, segment=self.segment, action=self.action, goal_urdf=self.goal,
                 tip=self.tip)


def schedule(targets: Sequence[Target]) -> np.ndarray:
    """The time each target begins, s from the start, and the end (len(targets) + 1)."""
    return np.concatenate([[0.0], np.cumsum([t.hold_s for t in targets])])


def preview(policy: Callable[[np.ndarray], np.ndarray], start_q, targets: Sequence[Target],
            sim: PreviewSim | None = None, moving: Sequence[str] | None = None, every: int | None = None) -> Preview:
    """Run `policy` in sim from `start_q` (URDF rad, at rest) through `targets`, each held its hold_s, with the real
    loop's observation (`observation`, the sim's true velocity) and speed targets. The policy is asked every `every`
    steps (default: its own `every`, 1 if it has none) and its action held in between, as its task does
    (`tasks.decide_every`); last_action is the action held before."""
    every = getattr(policy, "every", 1) if every is None else every
    sim = sim or PreviewSim()
    sim.reset(start_q)
    targets_q = SpeedTargets(sim.q, moving=moving)
    bounds = schedule(targets)
    n = round(bounds[-1] / C.POLICY_DT)
    t = np.arange(n + 1) * C.POLICY_DT
    q = np.zeros((n + 1, len(JOINTS)))
    action, goal = np.zeros_like(q), np.zeros_like(q)
    tips = np.zeros((n + 1, 3))
    segment = np.zeros(n + 1, dtype=int)
    q[0], goal[0] = sim.q, sim.q
    tips[0] = sim.tip()[0]
    held = np.zeros(len(JOINTS))
    for k in range(n):
        seg = int(np.searchsorted(bounds, k * C.POLICY_DT, side="right")) - 1
        if k % every == 0:
            pos, mat = sim.tip()
            held = policy(observation(sim.q, sim.qd, pos, mat, targets[seg], held))
        g = sim.step(held, targets_q)
        q[k + 1], action[k + 1], goal[k + 1], tips[k + 1], segment[k + 1] = sim.q, held, g, sim.tip()[0], seg
    return Preview(list(targets), t, q, segment, action, goal, tips, None if moving is None else tuple(moving))


# ---- checking the preview -----------------------------------------------------------------------------------------


def to_arm(settings, q_urdf) -> dict[str, float]:
    """URDF radians of JOINTS -> the arm's degrees (the dashboard's), through the saved map. Not wrapped: the encoders
    count past +-180 the same way."""
    out = {}
    for j, rad in zip(JOINTS, q_urdf, strict=True):
        s = settings.joint(j)
        out[j] = (math.degrees(float(rad)) - s.urdf_offset()) / s.urdf_dir()
    return out


def to_urdf(settings, deg: Mapping[str, float]) -> np.ndarray:
    """The arm's degrees -> URDF radians of JOINTS, through the saved map (robotic_arm's `to_urdf`)."""
    return np.array([math.radians(settings.joint(j).to_urdf(deg[j])) for j in JOINTS])


@dataclass
class PreviewCheck:
    """What checking a preview found: the problems (empty when it may run), the closest approach, the largest load."""

    problems: list[str] = field(default_factory=list)
    closest: clearance.Reading | None = None
    load: float = 0.0
    poses_checked: int = 0
    seconds: float = 0.0
    back: safety.Checked | None = None   # the one-joint moves from where the preview ends back to its start
    back_to: dict[str, float] | None = None   # where they go (arm degrees): the run's start, or a group's preset

    @property
    def ok(self) -> bool:
        return not self.problems


CHECK_WORKERS = max(1, min(10, (os.cpu_count() or 2) - 2))   # processes measuring clearance
_POOL: ProcessPoolExecutor | None = None
_WORKER_CHECKER: safety.Checker | None = None


def _start_worker(sessions) -> None:
    global _WORKER_CHECKER
    _WORKER_CHECKER = safety.Checker(sessions, moving=JOINTS)


def _clearance(pose: dict[str, float]):
    """One pose's clearance with the driven joints' slack, in a worker: (the problem or None, the reading)."""
    checker = _WORKER_CHECKER
    if checker is None:
        raise RuntimeError("_clearance runs in the pool's workers, which _start_worker gives a checker")
    reading = checker.clearance.worst(checker.urdf(pose))
    return reading.problem(), reading


def _pool(sessions) -> ProcessPoolExecutor:
    """The clearance workers, kept between checks: each builds its meshes' surfaces once (about 15 s)."""
    global _POOL
    if _POOL is None:
        import multiprocessing

        _POOL = ProcessPoolExecutor(CHECK_WORKERS, mp_context=multiprocessing.get_context("spawn"),
                                    initializer=_start_worker, initargs=(dict(sessions),))
        atexit.register(_POOL.shutdown, cancel_futures=True)
    return _POOL


def check_preview(prev: Preview, checker: safety.Checker, workers: bool = True,
                  load_from: Mapping[str, float] | None = None) -> PreviewCheck:
    """Every pose of the preview, as `safety` checks a route's: inside the dashboard's Min / Max and held, every
    pose, the load capped at LOAD_TOLERANCE over where the run starts (or `load_from`, arm degrees: a group's preset);
    and clear of the table and itself (5 cm,
    1 cm) with the driven joints 10 deg either side too, a pose every STEP_DEG of any joint's motion and each
    target's last. The slack is TRACK_DEG; no stop keeps a run within it since Dec 8 (`drive`). The
    clearances are measured in CHECK_WORKERS processes (`workers`), about 4 s a pose in one."""
    t_start = time.monotonic()
    settings = checker.settings
    poses = [to_arm(settings, q) for q in prev.q]
    cap = max(C.HOLD_MARGIN, checker.load_share(poses[0] if load_from is None else dict(load_from)) + LOAD_TOLERANCE)
    out = PreviewCheck()
    bad: dict[int, list[str]] = {}
    ends = set(np.flatnonzero(np.diff(prev.segment)).tolist()) | {len(poses) - 1}
    measured, last = [], None
    for i, pose in enumerate(poses):
        for j, s in checker.sessions.items():
            if j in pose and not s.box[0] - 1e-6 <= pose[j] <= s.box[1] + 1e-6:
                bad.setdefault(i, []).append(f"{j} {pose[j]:.1f} outside the dashboard's limits {s.box}")
        share = checker.load_share(pose)
        out.load = max(out.load, share)
        if share > cap + 1e-9:
            bad.setdefault(i, []).append(f"needs {share:.0%} of a motor's torque (at most {cap:.0%})")
        if last is None or i in ends or max(abs(pose[j] - last[j]) for j in JOINTS) >= safety.STEP_DEG:
            measured.append(i)
            last = pose
    if workers:
        results = list(_pool(checker.sessions).map(_clearance, [poses[i] for i in measured]))
    else:
        results = [((r := checker.clearance.worst(checker.urdf(poses[i]))).problem(), r) for i in measured]
    for i, (problem, _) in zip(measured, results, strict=True):
        if problem is not None:
            bad.setdefault(i, []).append(problem)
    out.poses_checked = len(measured)
    if results:
        from simgap.sim.clearance import lowest

        out.closest = lowest([r for _, r in results])
    for i in sorted(bad):
        out.problems.append(f"{prev.t[i]:6.2f} s ({prev.targets[prev.segment[i]].name}): "
                            + "; ".join(dict.fromkeys(bad[i])))
    if len(out.problems) > 12:
        out.problems = out.problems[:12] + [f"... and {len(out.problems) - 12} more poses"]
    out.seconds = time.monotonic() - t_start
    return out


# The way back (the user's call, Dec 8): after its targets, the arm comes back to where the run started (the preset) by
# one-joint moves at the dashboard's speed and ramp, as E1's moves into position, not by the policy: checked as a
# route's moves are, with E1's load cap (1 % over the start's), which lets it end at the preset (82 % of the shoulder's
# cap). These orders are tried first (the wrist, then the elbow before the shoulder, which carries the elbow's load),
# then the rest, BACK_ORDERS in all, each order's poses measured in the clearance workers.
BACK_FIRST = ("wrist_roll", "wrist_pitch", "forearm_roll", "elbow_pitch", "shoulder_pitch", "base_yaw")
BACK_ORDERS = 8
# The way back's table margin (the user's call, Dec 9): 4 cm, where the policy's own poses keep 5. DR+delta's test-04
# ends in sim with the shoulder at -138.5 deg and the elbow at 82.7, and none of the orders tried back from there kept
# the jaw more than 4.4 cm over the table.
BACK_FLOOR_M = 0.04


def _back_orders(first: Sequence[str] | None = None) -> list[tuple[str, ...]]:
    import itertools

    orders = [tuple(first)] if first else []
    orders.append(BACK_FIRST)
    for order in itertools.permutations(BACK_FIRST):
        if len(orders) >= BACK_ORDERS:
            break
        orders.append(order)
    return list(dict.fromkeys(orders))


def _sweep_poses(here: Mapping[str, float], goal: Mapping[str, float], order: Sequence[str],
                 step: float = safety.STEP_DEG) -> list[dict[str, float]]:
    """Every pose `safety.Checker.sweep` measures for the clearance on the one-joint moves from `here` to `goal` in
    `order` (a wrist joint's slack past each end too), so the workers can measure them first."""
    from simgap.sim.clearance import SLACK_DEG

    pose, out = dict(here), []
    for j in order:
        lo, hi = pose[j], goal[j]
        if abs(hi - lo) <= safety.MOVE_MIN_DEG:
            pose[j] = hi
            continue
        n = max(1, math.ceil(abs(hi - lo) / step))
        out += [pose | {j: float(d)} for d in np.linspace(lo, hi, n + 1)]
        if j not in C.DRIVEN:
            sign = 1.0 if hi >= lo else -1.0
            out += [pose | {j: float(end)} for d in np.linspace(0.0, SLACK_DEG, 3)[1:] for end in (lo - sign * d,
                                                                                                  hi + sign * d)]
        pose[j] = hi
    return out


class _Measured:
    """A checker's clearance, answering `worst` from readings the workers measured ahead, by pose."""

    def __init__(self, inner):
        self.inner, self.known = inner, {}

    @staticmethod
    def key(q_urdf: Mapping[str, float]) -> tuple:
        return tuple(round(float(q_urdf[j]), 7) for j in sorted(q_urdf))

    def worst(self, q_urdf):
        reading = self.known.get(self.key(q_urdf))
        return reading if reading is not None else self.inner.worst(q_urdf)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def way_back(here: Mapping[str, float], start: Mapping[str, float], checker: safety.Checker, load_cap: float,
             first: Sequence[str] | None = None, workers: bool = True) -> safety.Checked:
    """The one-joint moves from `here` back to `start` (arm degrees), checked with the table BACK_FLOOR_M away: the
    first of `_back_orders(first)` whose every pose passes, else the first order's problems. Each order's poses are measured in the workers first
    (`workers`), so an order takes seconds, not minutes."""
    goal = {j: float(start[j]) for j in JOINTS}
    here = {j: float(here[j]) for j in JOINTS}
    out = None
    inner = checker.clearance
    measured = _Measured(inner)
    checker.clearance = measured   # ty: ignore[invalid-assignment]  # stands in for the Clearance: all but `worst` passes through
    floor, checker.floor_m = checker.floor_m, BACK_FLOOR_M
    try:
        for order in _back_orders(first):
            if workers:
                poses = [p for p in _sweep_poses(here, goal, order) if measured.key(checker.urdf(p))
                         not in measured.known]
                for p, (_, r) in zip(poses, _pool(checker.sessions).map(_clearance, poses), strict=True):
                    measured.known[measured.key(checker.urdf(p))] = r
            checked = safety.moves(here, goal, checker, load_cap, orders=[order])
            out = out or checked
            if not checked.problems:
                return checked
    finally:
        checker.clearance = inner
        checker.floor_m = floor
    if out is None:
        raise ValueError("no order to check the way back in")
    return out


def one_joint_moves(checked: safety.Checked) -> list[safety.Move]:
    """A way back's steps: one-joint moves, the only kind `safety.moves` makes."""
    moves = [m for m in checked.steps if isinstance(m, safety.Move)]
    if len(moves) != len(checked.steps):
        raise TypeError("a way back holds one-joint moves only")
    return moves


def back_cap(checker: safety.Checker, start: Mapping[str, float]) -> float:
    """The way back's load cap: E1's, from where the run started."""
    return max(C.HOLD_MARGIN, checker.load_share(start) + safety.LOAD_TOLERANCE)


def check_lines(prev: Preview, check: PreviewCheck) -> list[str]:
    lines = []
    for i, target in enumerate(prev.targets):
        rows = np.flatnonzero(prev.segment == i)
        end = rows[-1] if len(rows) else 0
        err = np.linalg.norm(prev.tip[end] - np.asarray(target.pos)) * 1e3
        lines.append(f"  {target.name:14s} {target.split:5s} hold {target.hold_s:4.1f} s   the sim's tip ends "
                     f"{err:5.1f} mm from it")
    r = check.closest
    if r is not None:
        lines.append(f"{prev.total_s:.0f} s of policy; {check.poses_checked} poses measured in {check.seconds:.0f} s: "
                     f"lowest {r.floor_link.removesuffix('_link')} {r.floor_m * 100:.1f} cm, closest pair "
                     f"{r.gap_m * 1000:.0f} mm, load at most {check.load:.0%}")
    if check.back is not None and not check.back.problems:
        moved = [m.joint for m in one_joint_moves(check.back)]
        lines.append(f"then back to the start, one joint at a time: {', '.join(moved) or 'nothing to move'} (checked, "
                     "and checked again from where the arm stops)")
    if check.problems:
        lines.append("CHECK FAILED, nothing may move:\n  " + "\n  ".join(check.problems))
    else:
        lines.append(f"check passed: every pose inside the dashboard's limits and held, at least "
                     f"{clearance.FLOOR_M * 100:g} cm off the table and {clearance.GAP_M * 1000:g} mm between parts "
                     f"with the driven joints {clearance.SLACK_DEG:g} deg either side")
    return lines


# ---- the loop on the arm ------------------------------------------------------------------------------------------


class Strayed(recorder.Stopped):
    """The arm left the preview's path by more than TRACK_DEG: `connect` sends 0xF7 to every board."""


@dataclass
class PolicyLog:
    """One row per policy step on the arm (policy.npz): what the policy saw and did."""

    t_ns: list[int] = field(default_factory=list)          # the step's start, before its read
    t_read_ns: list[int] = field(default_factory=list)     # the newest encoder reading's midpoint
    q: list[np.ndarray] = field(default_factory=list)      # URDF rad, as observed
    qd: list[np.ndarray] = field(default_factory=list)     # rad/s, the filtered finite difference
    obs: list[np.ndarray] = field(default_factory=list)    # (36) float32
    action: list[np.ndarray] = field(default_factory=list)  # (6) the raw policy action
    goal: list[np.ndarray] = field(default_factory=list)   # (6) URDF rad, the joint targets after the action
    sent_deg: list[np.ndarray] = field(default_factory=list)  # (6) arm degrees after the dashboard's clamp
    segment: list[int] = field(default_factory=list)
    stale: list[int] = field(default_factory=list)         # joints that did not answer this step's read
    preview_row: list[int] = field(default_factory=list)
    stray_deg: list[np.ndarray] = field(default_factory=list)  # per joint, against that preview row
    compute_ms: list[float] = field(default_factory=list)  # read + policy + send
    decided: list[bool] = field(default_factory=list)      # whether the policy was asked this step (else held)

    def arrays(self) -> dict[str, np.ndarray]:
        n = len(JOINTS)
        return {
            "t_ns": np.array(self.t_ns, np.int64), "t_read_ns": np.array(self.t_read_ns, np.int64),
            "q_urdf": np.array(self.q, float).reshape(-1, n), "qd_urdf": np.array(self.qd, float).reshape(-1, n),
            "obs": np.array(self.obs, np.float32).reshape(-1, OBS_SIZE),
            "action": np.array(self.action, float).reshape(-1, n),
            "goal_urdf": np.array(self.goal, float).reshape(-1, n),
            "sent_deg": np.array(self.sent_deg, float).reshape(-1, n),
            "segment": np.array(self.segment, np.int32), "stale": np.array(self.stale, np.int32),
            "preview_row": np.array(self.preview_row, np.int32),
            "stray_deg": np.array(self.stray_deg, float).reshape(-1, n),
            "compute_ms": np.array(self.compute_ms, float), "joints": np.array(JOINTS, dtype=str),
            "decided": np.array(self.decided, bool),
        }

    def rate(self) -> dict[str, float | None]:
        """The loop's real rate: median and 95th percentile step period, ms, and steps a second."""
        if len(self.t_ns) < 2:
            return {"period_ms_median": None, "period_ms_p95": None, "steps_per_s": None,
                    "compute_ms_median": None}
        dt = np.diff(np.array(self.t_ns, np.int64)) / 1e6
        return {"period_ms_median": round(float(np.median(dt)), 2), "period_ms_p95": round(float(np.percentile(dt, 95)), 2),
                "steps_per_s": round(1e3 * len(dt) / float(dt.sum()), 1),
                "compute_ms_median": round(float(np.median(self.compute_ms)), 2)}


def _send(arm, log: recorder.TrialLog, sessions, goal_deg: dict[str, float], sent: dict[str, int]) -> None:
    """0xF5 to each joint whose target moved by at least a count since it was last sent, at the dashboard's speed and
    ramp (grouped by ramp), logged as the recorder logs them."""
    todo: dict[int, dict[str, float]] = {}
    counts = {}
    for j, deg in goal_deg.items():
        s = sessions[j]
        counts[j], _ = arm.joints[j].check_move(deg, s.speed_dps, s.acc, s.limits())   # LimitError: nothing sent
        if sent.get(j) != counts[j]:
            todo.setdefault(s.acc, {})[j] = deg
    for acc, goal in todo.items():
        t_ns = time.time_ns()
        ok = arm.move_joints(goal, speed_dps={j: sessions[j].speed_dps for j in goal}, acc=acc,
                             limits={j: sessions[j].limits() for j in goal}, timeout=CMD_TIMEOUT_S)
        for j, deg in goal.items():
            c, rpm = arm.joints[j].check_move(deg, sessions[j].speed_dps, acc, sessions[j].limits())
            log.cmd_t_ns.append(t_ns)
            log.cmd_joint.append(j)
            log.cmd_counts.append(c)
            log.cmd_rpm.append(rpm)
            log.cmd_acc.append(acc)
            log.cmd_ok.append(bool(ok.get(j)))
            if ok.get(j):
                sent[j] = c   # one not accepted (or not answered in time) goes again next step


def drive(arm, sessions: Mapping[str, Session], policy: Callable[[np.ndarray], np.ndarray], prev: Preview, settings,
          stop: threading.Event | None = None, on_sample: Callable[[str, float], None] | None = None,
          on_step: Callable[[int, float, int, int, np.ndarray], None] | None = None, mocap=None,
          track_deg: float | None = None, log: recorder.TrialLog | None = None,
          plog: PolicyLog | None = None) -> tuple[recorder.TrialLog, PolicyLog]:
    """Run the policy on the arm through `prev`'s targets, held as long, every POLICY_DT, from where it stands (where
    the preview started). The policy is asked every `policy.every` steps' worth of time (0.1 s for
    ArmReachPoseDash10) and its action held in between, as in the preview; the targets move every step. Raises
    Strayed past `track_deg` off the preview's path (None, the default: never), BoardSilent on a silent board, Stopped
    on `stop`.
    `on_step(k, seconds, target index, preview row, stray deg)` sees every step. `log`, `plog`: filled in place, so a
    caller keeps what a stopped run recorded."""
    targets = prev.targets
    bounds = schedule(targets)
    log = recorder.TrialLog() if log is None else log
    plog = PolicyLog() if plog is None else plog
    kin, vel = Kinematics(), VelocityFilter()
    speed: SpeedTargets | None = None
    silence = recorder.Silence(JOINTS)
    sent: dict[str, int] = {}
    deg: dict[str, float] = {}
    held = np.zeros(len(JOINTS))   # the action held, and the last_action the policy sees
    decide_s = getattr(policy, "every", 1) * C.POLICY_DT
    next_decision = 0.0
    if mocap is not None:
        mocap.begin()
    try:
        recorder.snapshot(arm, log, on_sample)
        deg |= recorder._read_into(arm, log, JOINTS, on_sample)
        missing = [j for j in JOINTS if j not in deg]
        if missing:
            raise recorder.BoardSilent(f"no encoder reading from {', '.join(missing)}: nothing moved")
        silence.heard(JOINTS)
        t0 = time.monotonic()
        k = 0
        while (elapsed := time.monotonic() - t0) < bounds[-1]:
            recorder._check(stop)
            t_start = time.time_ns()
            got = recorder._read_into(arm, log, JOINTS, on_sample) if k else {}
            silence.heard(got)
            silence.check()
            deg |= got
            q = to_urdf(settings, deg)
            qd = vel(q, time.monotonic() - t0)
            seg = int(np.searchsorted(bounds, elapsed, side="right")) - 1
            row, stray = prev.match(q, elapsed)
            if track_deg is not None and stray.max() > track_deg:   # before this step sends anything
                worst = int(np.argmax(stray))
                raise Strayed(f"{JOINTS[worst]} is {stray[worst]:.1f} deg from the preview's path at {elapsed:.1f} s "
                              f"(the most allowed: {track_deg:g})")
            pos, mat = kin.tip(q - qd * C.TIMESTEP)   # as the env reads it: one physics substep before its angles
            obs = observation(q, qd, pos, mat, targets[seg], held)
            decided = elapsed + 1e-9 >= next_decision
            if decided:
                held = policy(obs)
                next_decision += decide_s
                if next_decision <= elapsed:   # behind: the next decision a whole period from now
                    next_decision = elapsed + decide_s
            if speed is None:
                speed = SpeedTargets(q, moving=prev.moving)   # the targets start where the encoders put the arm
            goal = speed(held)
            goal_deg = {j: sessions[j].clamp(d) for j, d in to_arm(settings, goal).items()}
            _send(arm, log, sessions, goal_deg, sent)
            action = held
            plog.t_ns.append(t_start)
            plog.t_read_ns.append(log.enc_t_ns[-1] if log.enc_t_ns else t_start)
            plog.q.append(q)
            plog.qd.append(qd)
            plog.obs.append(obs)
            plog.decided.append(decided)
            plog.action.append(action)
            plog.goal.append(goal)
            plog.sent_deg.append(np.array([goal_deg[j] for j in JOINTS]))
            plog.segment.append(seg)
            plog.stale.append(len(JOINTS) - len(got) if k else 0)
            plog.preview_row.append(row)
            plog.stray_deg.append(stray)
            plog.compute_ms.append((time.time_ns() - t_start) / 1e6)
            if on_step is not None:
                on_step(k, elapsed, seg, row, stray)
            k += 1
            wait = t0 + k * C.POLICY_DT - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                k = max(k, int((time.monotonic() - t0) / C.POLICY_DT))   # behind: the next step right away
        recorder.snapshot(arm, log, on_sample)
    finally:
        if mocap is not None:
            log.mocap = mocap.end()
    return log, plog


# ---- the trial's files --------------------------------------------------------------------------------------------


def trial_name(method: str, label: str, session_dir: Path) -> str:
    """e2_pose_<method>_<label>_r<n> (the label: the targets' run, else their split), numbered after those the
    session has."""
    n = 1
    while recorder.done(session_dir / f"e2_pose_{method}_{label}_r{n}"):
        n += 1
    return f"e2_pose_{method}_{label}_r{n}"


def save(trial_dir: Path, *, method: str, policy: Decides, prev: Preview, check: PreviewCheck, log: recorder.TrialLog,
         plog: PolicyLog, sessions, arm, extra: dict | None = None) -> None:
    """docs/data.md's files (cmd.npz, enc.npz, mocap.npz, meta.json) plus policy.npz (every step: observation, raw
    action, joint targets) and preview.npz (the sim's run it was checked against). meta.json holds every joint's
    zero, the moving ones' and the held ones' alike. Written via a temporary folder, so a trial is all there or not."""
    tmp = trial_dir.with_name(trial_dir.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    cmd, enc = recorder.arrays(log)
    recorder.save_arrays(tmp / "cmd.npz", cmd)
    recorder.save_arrays(tmp / "enc.npz", enc)
    if log.mocap is not None:
        recorder.save_arrays(tmp / "mocap.npz", log.mocap)
    recorder.save_arrays(tmp / "policy.npz", plog.arrays())
    prev.save(tmp / "preview.npz")
    bounds = schedule(prev.targets)
    t0 = plog.t_ns[0] if plog.t_ns else None
    splits = sorted({t.split for t in prev.targets})
    r = check.closest
    meta = {
        "experiment": "E2",
        "method": method,
        "task": POLICY_ENV,
        "policy": policy.describe(),
        "joints": list(JOINTS),
        "moving": list(JOINTS) if prev.moving is None else list(prev.moving),
        "split": splits[0] if len(splits) == 1 else splits,
        "targets": [asdict(t) | {"start_s": float(bounds[i]), "end_s": float(bounds[i + 1]),
                                 "start_ns": None if t0 is None else int(t0 + bounds[i] * 1e9)}
                    for i, t in enumerate(prev.targets)],
        "loop": {"policy_dt_s": C.POLICY_DT, "velocity_tau_s": VEL_TAU,
                 "action": "each joint's speed, a share of its dashboard speed (components.VelocityTargets)",
                 "deadzone": tasks.DASH_DEADZONE,
                 "speed_rad_s": actuator.session_caps(joints=JOINTS).speed.tolist(),
                 "steps": len(plog.t_ns), **plog.rate(),
                 "stale_reads": int(np.sum(plog.stale)) if plog.stale else 0,
                 "stray_deg_max": float(np.max(plog.stray_deg)) if plog.stray_deg else None},
        "preview_check": {"poses_checked": check.poses_checked, "load_max": round(check.load, 3),
                          "floor_m": None if r is None else r.floor_m, "gap_m": None if r is None else r.gap_m},
        "session_caps": {j: asdict(sessions[j]) for j in JOINTS},
        "joint_map": {j.name: {"can_id": j.config.can_id, "gear_ratio": j.config.gear_ratio, "sign": j.config.sign,
                               "zero_deg": j.zero_deg} for j in arm.joints.values()},
        "urdf_map": {j: {"offset_deg": arm.joints[j].settings.urdf_offset(), "direction": arm.joints[j].settings.urdf_dir()}
                     for j in JOINTS if arm.joints[j].settings is not None},
        "recorded": {"commands": len(log.cmd_t_ns), "rejected": len(log.cmd_ok) - sum(log.cmd_ok),
                     "encoder_reads": len(log.enc_t_ns), "missed_reads": log.missed_reads,
                     "read_rate_hz": round(recorder.read_rate(log, JOINTS), 1),
                     "rtt_ms_median": float(np.median(log.enc_rtt_ns) / 1e6) if log.enc_t_ns else None,
                     "mocap_rows": None if log.mocap is None else len(log.mocap["t_ns"])},
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        **(extra or {}),
    }
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    shutil.rmtree(trial_dir, ignore_errors=True)
    tmp.rename(trial_dir)


# ---- one whole run: preview, check, drive, save -------------------------------------------------------------------


def plan(policy: Callable[[np.ndarray], np.ndarray], targets: Sequence[Target], start_deg: Mapping[str, float],
         settings, checker: safety.Checker, back: bool = True, workers: bool = True,
         moving: Sequence[str] | None = None, back_to: Mapping[str, float] | None = None,
         load_from: Mapping[str, float] | None = None) -> tuple[Preview, PreviewCheck]:
    """The preview from `start_deg` (arm degrees: where the arm stands, or the preset) through `targets`, checked, and
    with `back` the one-joint moves from where it ends back to `back_to` (default: the start), checked too
    (`way_back`): a group's runs start where the one before ended, but go back to the preset. moving: only these
    joints move (`SpeedTargets`). load_from: the pose the load cap counts from (`check_preview`; default the start):
    a group's preset."""
    q0 = to_urdf(settings, start_deg)
    prev = preview(policy, q0, list(targets), moving=moving)
    check = check_preview(prev, checker, workers, load_from)
    if back:
        goal = {j: float((start_deg if back_to is None else back_to)[j]) for j in JOINTS}
        check.back = way_back(to_arm(settings, prev.q[-1]), goal, checker, back_cap(checker, goal), workers=workers)
        check.back_to = goal
        check.problems += [f"the way back: {p}" for p in check.back.problems]
    return prev, check


def record(arm, sessions, policy: Decides, prev: Preview, check: PreviewCheck, session_dir: Path, method: str, *,
           settings, dry_run: bool, stop: threading.Event | None = None, on_sample=None, on_step=None, mocap=None,
           say: Callable[[str], None] = print, extra: dict | None = None,
           on_start: Callable[[str], None] | None = None, on_saved: Callable[[str], None] | None = None,
           checker: safety.Checker | None = None, on_back: Callable[[], None] | None = None,
           workers: bool = True, go_back_after: bool = True, track_deg: float | None = None) -> Path:
    """Drive the checked preview's policy on the arm and save the trial into `session_dir`; then, if the check laid out
    a way back (`plan(back=True)`) and `go_back_after`, check it again from where the arm stopped (`checker`) and move
    each joint back to where the run started, one at a time (`on_back` told first). The way back is in the run's
    folder (route.json, moves.npz), not the trial's. Without `go_back_after` (a group's runs but its last) the arm stays
    at the run's last target, for the next run to start from. A stopped run keeps what it recorded, as <trial>_stopped
    (data, but not a finished trial), and the stop goes on up. `on_start(trial)` is told just before the arm moves,
    `on_saved(folder name)` once its files are written."""
    if check.back is not None and checker is None:
        raise ValueError("the way back needs the checker, to check it again from where the arm stops")
    if not check.ok:
        raise RuntimeError("the preview failed its check: nothing moves")
    recorder.new_session(session_dir, [], arm, dry_run)
    if mocap is not None:
        recorder.add_to_session(session_dir, "mocap", mocap.info())
    name = trial_name(method, prev.targets[0].run or prev.targets[0].split, session_dir)
    run_dir = session_dir / "runs" / time.strftime("%Y-%m-%dT%H-%M-%S")
    step = {"index": 0, "kind": "policy", "name": name, "trial": name, "pose_deg": to_arm(settings, prev.q[0]),
            "t_start_ns": time.time_ns(), "t_end_ns": None, "done": False}
    route = {"started_at": datetime.now().astimezone().isoformat(timespec="seconds"), "dry_run": dry_run,
             "kind": "policy", "steps": [step]}
    stale = mocap.stale() if mocap is not None else []
    if stale:
        say(f"  warning: no recent pose from {stale}")
    log, plog = recorder.TrialLog(), PolicyLog()
    stopped = None
    if on_start is not None:
        on_start(name)
    try:
        drive(arm, sessions, policy, prev, settings, stop, on_sample, on_step, mocap, track_deg=track_deg, log=log,
              plog=plog)
        step["done"] = True
    except BaseException as e:
        stopped = step["stopped"] = repr(e)
        raise
    finally:
        step["t_end_ns"] = time.time_ns()
        recorder.write_run(run_dir, route, recorder.TrialLog())
        if plog.t_ns or log.enc_t_ns:   # a run stopped at its first step still has its encoder readings
            trial_dir = session_dir / (name if stopped is None else f"{name}_stopped")
            save(trial_dir, method=method, policy=policy, prev=prev, check=check, log=log, plog=plog,
                 sessions=sessions, arm=arm, extra={"dry_run": dry_run, "mocap_stale_at_start": stale,
                                                    "stopped": stopped,
                                                    # track_deg: the stop off the preview's path, None for none
                                                    "track_check": {"track_deg": track_deg, "lag_s": LAG_S,
                                                                    "lead_s": LEAD_S},
                                                    **(extra or {})})
            if on_saved is not None:
                on_saved(trial_dir.name)
            rate = plog.rate()
            say(f"  {trial_dir.name}: {len(plog.t_ns)} steps, {rate['steps_per_s']} a second (period median "
                f"{rate['period_ms_median']} ms, p95 {rate['period_ms_p95']}; read + policy + send "
                f"{rate['compute_ms_median']} ms), {len(log.cmd_t_ns)} commands, off the preview's path at most "
                f"{max(map(np.max, plog.stray_deg), default=0.0):.1f} deg")
    if go_back_after and check.back is not None and checker is not None:   # a way back comes with its checker
        start = dict(check.back_to) if check.back_to is not None else to_arm(settings, prev.q[0])
        back = {"index": 1, "kind": "back", "name": "back to the start", "pose_deg": start,
                "t_start_ns": time.time_ns(), "t_end_ns": None, "done": False}
        route["steps"].append(back)
        moves = recorder.TrialLog()
        try:
            if on_back is not None:
                on_back()
            back["done"] = come_back(arm, sessions, start, checker, check.back, stop, on_sample, moves, say, workers)
        finally:
            back["t_end_ns"] = time.time_ns()
            recorder.write_run(run_dir, route, moves)
    return session_dir / name


def go_back(arm, sessions, session_dir: Path, start: Mapping[str, float], checker: safety.Checker,
            planned: safety.Checked | None, *, dry_run: bool, stop=None, on_sample=None,
            say: Callable[[str], None] = print, workers: bool = True) -> bool:
    """Back to `start` (arm degrees: the preset) from where the arm stands, as a run's way back is (`come_back`,
    checked again from there; `planned`, the order tried first), recorded in a run folder of its own (route.json,
    moves.npz): when a group ends between its runs, with the arm at a target. False, and nothing moved, if no order
    passes: bring the arm back from the dashboard then."""
    run_dir = session_dir / "runs" / time.strftime("%Y-%m-%dT%H-%M-%S")
    back = {"index": 0, "kind": "back", "name": "back to the start", "pose_deg": {j: float(start[j]) for j in JOINTS},
            "t_start_ns": time.time_ns(), "t_end_ns": None, "done": False}
    route = {"started_at": datetime.now().astimezone().isoformat(timespec="seconds"), "dry_run": dry_run,
             "kind": "back", "steps": [back]}
    moves = recorder.TrialLog()
    try:
        back["done"] = come_back(arm, sessions, start, checker, planned or safety.Checked(steps=[]), stop, on_sample,
                                 moves, say, workers)
    finally:
        back["t_end_ns"] = time.time_ns()
        recorder.write_run(run_dir, route, moves)
    return bool(back["done"])


def come_back(arm, sessions, start: Mapping[str, float], checker: safety.Checker, planned: safety.Checked, stop,
              on_sample, moves: recorder.TrialLog, say: Callable[[str], None] = print, workers: bool = True) -> bool:
    """Back to `start` (arm degrees) by one-joint moves, checked again from where the arm stands, the planned order
    first (`way_back`). False, and nothing moved, if the arm cannot be read or no order passes: bring it back from
    the dashboard then."""
    read = arm.read_positions(list(JOINTS), timeout=0.3)
    missing = [j for j in JOINTS if j not in read]
    if missing:
        say(f"no encoder reading from {missing}: the arm stays where it is; bring it back from the dashboard")
        return False
    here = {j: read[j].deg for j in JOINTS}
    first = [m.joint for m in one_joint_moves(planned)]
    say("checking the way back from where the arm stopped ...")
    checked = way_back(here, start, checker, back_cap(checker, start), first=first, workers=workers)
    if checked.problems:
        say("the way back failed its check, so the arm stays where it is; bring it back from the dashboard:\n  "
            + "\n  ".join(checked.problems[:6]))
        return False
    moves_back = one_joint_moves(checked)
    say("back to the start: " + ", ".join(f"{m.joint} to {m.to_deg:.1f}" for m in moves_back))
    for m in moves_back:
        recorder.move_to(arm, sessions, {m.joint: m.to_deg}, stop=stop, on_sample=on_sample, log=moves)
    return True


def run(arm, sessions, policy: Decides, targets: Sequence[Target], session_dir: Path, method: str, *, settings,
        checker: safety.Checker, dry_run: bool, confirm: Callable[[str], bool], back: bool = True,
        moving: Sequence[str] | None = None, say: Callable[[str], None] = print, **kwargs) -> Path | None:
    """From where the arm stands: preview, check, ask `confirm`, then `record`. None when nothing moved."""
    read = arm.read_positions(list(JOINTS), timeout=0.3)
    missing = [j for j in JOINTS if j not in read]
    if missing:
        say(f"no encoder reading from {missing}: nothing moved")
        return None
    start = {j: read[j].deg for j in JOINTS}
    say("The arm stands at " + ", ".join(f"{j} {d:.1f}" for j, d in start.items()))
    say(f"previewing {len(targets)} targets in sim from there, and checking every pose ...")
    prev, check = plan(policy, targets, start, settings, checker, back, moving=moving)
    say("\n".join(check_lines(prev, check)))
    if not check.ok:
        return None
    if not confirm(f"{'DRY RUN: simulated arm. ' if dry_run else ''}The policy will drive the arm for "
                   f"{prev.total_s:.0f} s through {len(prev.targets)} targets"
                   + (", then each joint goes back to the start, one at a time" if back else "")
                   + f", into {session_dir.name}.\n\nTable clear, base screwed down, power switch in reach?"):
        say("cancelled: nothing moved")
        return None
    return record(arm, sessions, policy, prev, check, session_dir, method, settings=settings, dry_run=dry_run, say=say,
                  checker=checker, **kwargs)


# ---- groups: a split's runs one after another (the recording window's "all train" and "all test") -----------------


GROUPS = {"all train": "train", "all test": "test"}   # the window's run list: each group, and the split it runs
LEFT_OUT = {   # runs no group takes, and why; each can still be run on its own
    "test-07": "the nominal policy (posedash_v4b_s2) ends it with the shoulder at -150 deg, and every way back from "
               "there puts the gripper into the table, so neither policy runs it (the user's call, Dec 8)",
}
LEFT_OUT_BY_METHOD = {   # runs one method's group does not take, and why; each can still be run on its own
    "nominal_delta": {
        "test-04": "nominal + delta (posedash_v4b_delta_s0) ends it with the shoulder at -141.5 deg and the elbow at 84, "
                   "and every way back from there takes the gripper 2.5 cm over the table, under the way back's 4 cm "
                   "(the user's call, Dec 9)",
    },
}
PRESET_DEG = 2.0   # a grouped run starts only with every joint this close to the preset (0), where the last one left it


def left_out(method: str = "") -> dict[str, str]:
    """The runs a group by `method` leaves out, and why: LEFT_OUT's, and the method's own (LEFT_OUT_BY_METHOD)."""
    return LEFT_OUT | LEFT_OUT_BY_METHOD.get(method, {})


def group_runs(path: Path, split: str, method: str = "") -> tuple[list[str], list[str]]:
    """The runs of `split` in a targets file, in its order, but those a group by `method` leaves out (`left_out`);
    and those it left out."""
    with Path(path).open("rb") as f:
        cfg = tomllib.load(f)
    names = dict.fromkeys(t["run"] for t in cfg.get("target", []) if t.get("run") and t.get("split") == split)
    out = left_out(method)
    return [r for r in names if r not in out], [r for r in names if r in out]


def recorded(session_dir: Path, method: str, run: str, sha256: str | None) -> int:
    """How many finished trials of `run` by `method` the session holds that the checkpoint with this sha256 recorded
    with every joint moving: a stopped trial, a one-joint run or another policy's under the same name does not count."""
    name = re.compile(rf"e2_pose_{re.escape(method)}_{re.escape(run)}_r\d+")
    session_dir = Path(session_dir)
    if not session_dir.is_dir():
        return 0
    n = 0
    for trial in session_dir.iterdir():
        if not name.fullmatch(trial.name) or not recorder.done(trial):
            continue
        meta = json.loads((trial / "meta.json").read_text())
        if (meta.get("stopped") is None and meta.get("moving") == list(JOINTS)
                and meta.get("policy", {}).get("sha256") == sha256):
            n += 1
    return n


def round_left(counts: Mapping[str, int]) -> tuple[int, list[str]]:
    """A group's round under way (1: every run once, 2: every run again, ...) and its runs not yet recorded in it, in
    order: those recorded the fewest times. So a stopped group goes on where it stopped, a finished one starts its next
    round, and a run recorded again on its own does not make the group record every other run again."""
    low = min(counts.values(), default=0)
    return low + 1, [r for r, c in counts.items() if c == low]


def chained(previews: Sequence[Preview], back: safety.Checked | None, sessions: Mapping[str, Session], settings
            ) -> tuple[Preview, list[float], float]:
    """A group's runs as one timeline for the window: each run's preview after the one before (each starts where the
    one before ends, as a group runs them), then `back`, the way back from the last one's end, one joint at a time at
    the dashboard's speed and ramp (E1's frames). Also when each run starts, and the way back, s. The way back's rows
    keep the last target, with no tip (NaN)."""
    from simgap.record import e1

    if not previews:
        raise ValueError("no runs to chain")
    if not math.isclose(e1.FRAME_DT, C.POLICY_DT):
        raise ValueError("the way back's frames must come every policy step")
    parts, starts, n_targets, t0 = [], [], 0, 0.0
    for i, p in enumerate(previews):
        rows = slice(0 if i == 0 else 1, None)   # a run's first row is where the one before ended
        starts.append(t0)
        parts.append((p.t[rows] + t0, p.q[rows], p.segment[rows] + n_targets, p.action[rows], p.goal[rows],
                      p.tip[rows]))
        n_targets += len(p.targets)
        t0 += p.total_s
    back_at = t0
    if back is not None and back.steps:
        frames = list(e1.frames(back, dict(sessions)))
        q = np.array([to_urdf(settings, pose) for _, _, _, pose in frames])
        t = back_at + np.array([f[0] for f in frames]) + C.POLICY_DT
        parts.append((t, q, np.full(len(t), n_targets - 1), np.zeros_like(q), q, np.full((len(t), 3), np.nan)))
    t, q, segment, action, goal, tip = (np.concatenate(x) for x in zip(*parts, strict=True))
    targets = [target for p in previews for target in p.targets]
    return Preview(targets, t, q, segment, action, goal, tip), starts, back_at


def back_seconds(check: PreviewCheck, sessions: Mapping[str, Session]) -> float:
    """About how long the way back takes: each one-joint move at its joint's dashboard speed, ramping up and down."""
    if check.back is None or check.back.problems:
        return 0.0
    out = 0.0
    for m in one_joint_moves(check.back):
        s = sessions[m.joint]
        out += abs(m.to_deg - m.pose[m.joint]) / s.speed_dps + s.speed_dps / s.accel_dps2
    return out


# ---- the terminal -------------------------------------------------------------------------------------------------


def pick_targets(args) -> list[Target]:
    if args.targets:
        return load_targets(Path(args.targets), args.split, args.only, args.run)
    return bank_targets(args.bank, args.seed, args.hold)


def moving(args) -> tuple[str, ...] | None:
    if not args.move:
        return None
    joints = tuple(j.strip() for j in args.move.split(",") if j.strip())
    unknown = [j for j in joints if j not in JOINTS]
    if unknown:
        raise SystemExit(f"--move: no joint {', '.join(unknown)} (one of {', '.join(JOINTS)})")
    return joints


def cmd_preview(args) -> None:
    from simgap.record import e1

    targets = pick_targets(args)
    policy = Policy(args.checkpoint)
    sessions = e1.sessions_for()
    checker = safety.Checker(sessions, moving=JOINTS)
    from robotic_arm.settings import load

    t = time.monotonic()
    prev, check = plan(policy, targets, {j: 0.0 for j in JOINTS}, load(), checker, back=not args.no_back,
                       moving=moving(args))
    print("From the preset:\n" + "\n".join(check_lines(prev, check)) + f"\n({time.monotonic() - t:.0f} s)")


def cmd_run(args) -> None:
    from robotic_arm.settings import load

    from simgap.record import e1
    from simgap.robot import arm as robot

    targets = pick_targets(args)
    splits = {t.split for t in targets}
    if len(splits) != 1:
        raise SystemExit(f"a run takes one split's targets, not {sorted(splits)}: pass --split")
    if "none" in splits and not args.dry_run:
        raise SystemExit("bank targets are for dry runs: a real run takes P3's split from a --targets file")
    if args.checkpoint is None and not args.dry_run:
        raise SystemExit("a real run needs a trained --checkpoint")
    if not args.dry_run and not args.no_mocap:
        raise SystemExit("with OptiTrack, run from the window (simgap.record.window): it checks the encoders "
                         "against OptiTrack and keeps the live guard. Or pass --no-mocap.")
    policy = Policy(args.checkpoint)
    session_dir = Path(args.session)
    if args.dry_run and not session_dir.name.endswith("_dry"):
        session_dir = session_dir.with_name(session_dir.name + "_dry")
    settings = load()
    preset = {j: 0.0 for j in JOINTS}
    with robot.connect(args.channel, args.interface, dry_run=args.dry_run, start_deg=preset) as arm:
        sessions = e1.sessions_for(arm)
        print("The dashboard's settings, which every move keeps:\n" + e1.caps_line(sessions))
        checker = safety.Checker(sessions, moving=JOINTS)

        def confirm(text: str) -> bool:
            print(text)
            return args.dry_run or args.yes or input("Type go to start moving the arm: ").strip() == "go"

        def on_step(k, elapsed, seg, row, stray) -> None:
            if k % 50 == 0:
                print(f"  {elapsed:6.1f} s  target {seg + 1}  off the preview's path {stray.max():4.1f} deg")

        path = run(arm, sessions, policy, targets, session_dir, args.method, settings=settings, checker=checker,
                   dry_run=args.dry_run, confirm=confirm, on_step=on_step, back=not args.no_back,
                   moving=moving(args))
        if path is not None:
            print(f"recorded {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("preview", "run the policy in sim from the preset and check every pose; nothing connects"),
                       ("run", "run the policy on the arm (or on simulated boards with --dry-run)")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--checkpoint", type=Path, help="model_<it>.pt; omitted: an untrained policy (dry runs)")
        p.add_argument("--targets", help="a TOML of targets (P3's configs/pose_targets.toml)")
        p.add_argument("--split", choices=("train", "test"), help="only this split's targets")
        p.add_argument("--only", help="only targets whose name contains this")
        p.add_argument("--run", help="only this run's targets (e.g. test-03, train-2)")
        p.add_argument("--bank", type=int, default=3, help="without --targets: this many bank targets (dry runs)")
        p.add_argument("--seed", type=int, default=1, help="which bank targets")
        p.add_argument("--hold", type=float, default=HOLD_S, help="bank targets' hold, s")
        p.add_argument("--no-back", action="store_true", help="no last target back at the start")
        p.add_argument("--move", help="only these joints move, e.g. base_yaw (a first run on the arm); the rest hold")
        if name == "run":
            p.add_argument("--session", required=True, help="the session's folder, data/YYYY-MM-DD_<tag>")
            p.add_argument("--method", default="dr", help="the trial name's method: dr (M1), nominal (M0), ...")
            p.add_argument("--dry-run", action="store_true", help="simulated boards; print the motion frames")
            p.add_argument("--no-mocap", action="store_true", help="a real run without OptiTrack")
            p.add_argument("--channel", help="the CAN adapter: slcan's serial port (found if omitted), or can0")
            p.add_argument("--interface", default="slcan", choices=("slcan", "socketcan"))
            p.add_argument("--yes", action="store_true", help="do not ask before moving")
    args = parser.parse_args(argv)
    (cmd_preview if args.command == "preview" else cmd_run)(args)


if __name__ == "__main__":
    main()
