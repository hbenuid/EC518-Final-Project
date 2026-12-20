"""Recreate a recorded trial, or a whole run, in sim from its recorded files alone (our requirement, Dec 7).

    uv run python -m simgap.record.replay --session data/2026-12-07_e1_old --trial e1_base_yaw_steps-s0_r1
    uv run python -m simgap.record.replay --session data/2026-12-07_e1_old --run 2026-12-07T14-03-11

It reads nothing but the recording: session.json (each joint's gear ratio, sign and zero; the URDF map in the arm's
saved settings; both repos' commits) and the trial's cmd.npz and enc.npz, or a run's route.json and moves.npz with
the trials it lists. Not the live settings, not configs/. The model is the arm's (simgap.sim.scene, `all`) with the
actuator model of docs/sim.md, from the URDF at the pinned robotic-arm commit: it warns if that is not the commit the
session ran under.

- Every joint starts where its first reading put it: a trial reads every joint before its first command, so the
  joints held still are on record too.
- Every command the board accepted goes in at its recorded time, with its own target (counts, through the joint's
  map, to the URDF), speed (speed_rpm, through the gear ratio) and ramp (acc): the driver's trapezoid toward it
  (actuator.Ramp), followed by the position servo. A joint with no command holds where it started.
- The joints' range limits, and the motors' target ranges, are lifted: the real arm kept its own limits as it ran, and
  some of its poses lie past the URDF's ranges (the shoulder's preset at URDF -134.4, wrist_roll's map at 178.9:
  docs/project-log.md R5). The torque caps stay.

The result is q_sim (docs/experiments.md), written to runs/replay/<session>/<name>.npz beside the encoder's angles,
with the RMS of q_sim - q_enc per joint (e_motor) printed.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from simgap.sim import actuator, scene
from simgap.sim import constants as C

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "runs" / "replay"
COUNTS_PER_REV = 16384          # the boards' 0x31 coordinate: counts per motor turn
ARM_JOINTS = C.DRIVEN + C.WRIST


@dataclass
class Recording:
    """What was sent and read, on one clock, with the session's maps."""

    name: str
    joints: dict[str, dict]                  # name -> {gear_ratio, sign, zero_deg}, as the session recorded them
    urdf: dict[str, tuple[float, float]]     # name -> (urdf_offset_deg, urdf_direction)
    cmd: dict[str, np.ndarray]
    enc: dict[str, np.ndarray]
    robotic_arm_commit: str | None

    def deg(self, joint: str, counts) -> np.ndarray:
        """Encoder or target counts as the arm's degrees (robotic_arm's Joint.counts_to_deg)."""
        j = self.joints[joint]
        return j["zero_deg"] + j["sign"] * np.asarray(counts, float) / (COUNTS_PER_REV / 360.0 / j["gear_ratio"])

    def to_urdf(self, joint: str, deg) -> np.ndarray:
        offset, direction = self.urdf.get(joint, (0.0, 1.0))
        return offset + direction * np.asarray(deg, float)

    def from_urdf(self, joint: str, urdf_deg) -> np.ndarray:
        offset, direction = self.urdf.get(joint, (0.0, 1.0))
        return (np.asarray(urdf_deg, float) - offset) / direction


def _session(session_dir: Path) -> tuple[dict, dict, str | None]:
    s = json.loads((session_dir / "session.json").read_text())
    joints = {j["name"]: j for j in s["joints"]}
    urdf = {name: (float(v.get("urdf_offset_deg", 0.0)), float(v.get("urdf_direction", 1)))
            for name, v in s["arm_settings"]["joints"].items()}
    return joints, urdf, s.get("robotic_arm_commit")


def _load(path: Path, prefix: str = "") -> dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k.removeprefix(prefix): f[k] for k in f.files if k.startswith(prefix)}


def _concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    parts = [p for p in parts if len(p["t_ns"])]
    if not parts:
        raise ValueError("nothing recorded")
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(out["t_ns"], kind="stable")
    return {k: v[order] for k, v in out.items()}


def load_trial(session_dir: Path, trial: str) -> Recording:
    joints, urdf, commit = _session(session_dir)
    d = session_dir / trial
    return Recording(trial, joints, urdf, _load(d / "cmd.npz"), _load(d / "enc.npz"), commit)


def load_run(session_dir: Path, run: str) -> Recording:
    """A whole run: its moves into position and every trial it finished, in time order."""
    joints, urdf, commit = _session(session_dir)
    d = session_dir / "runs" / run
    route = json.loads((d / "route.json").read_text())
    cmd, enc = [_load(d / "moves.npz", "cmd_")], [_load(d / "moves.npz", "enc_")]
    for step in route["steps"]:
        if step["kind"] == "trial" and (session_dir / step["trial"] / "meta.json").exists():
            cmd.append(_load(session_dir / step["trial"] / "cmd.npz"))
            enc.append(_load(session_dir / step["trial"] / "enc.npz"))
    return Recording(f"run_{run}", joints, urdf, _concat(cmd), _concat(enc), commit)


@dataclass
class Replay:
    t_s: np.ndarray                         # from the recording's first reading
    q_sim: dict[str, np.ndarray]            # the arm's degrees, every sim step
    q_enc: dict[str, tuple[np.ndarray, np.ndarray]]   # (t_s, degrees) as recorded
    t0_ns: int = 0                          # the recording's clock at t_s = 0
    motors: tuple[str, ...] = ()            # the order of ctrl's columns
    ctrl: np.ndarray | None = None          # (steps, motors) the servo's target over each step, URDF rad: the ramp
                                            # plus its feedforward. q_sim's row of a step is the state at its end.

    def rms(self) -> dict[str, float]:
        """RMS of q_sim - q_enc per joint, q_sim taken at each reading's time (e_motor, docs/experiments.md)."""
        out = {}
        for j, (t, q) in self.q_enc.items():
            inside = (t >= self.t_s[0]) & (t <= self.t_s[-1])
            if inside.sum() > 1:
                out[j] = float(np.sqrt(np.mean((np.interp(t[inside], self.t_s, self.q_sim[j]) - q[inside]) ** 2)))
        return out


def model() -> mujoco.MjModel:
    """The `all` arm, every joint's range limit lifted, and every motor's target range with it (the module's notes):
    a target clamped to the URDF's range would pull the shoulder from its preset (URDF -134.4) to -120. The torque
    caps stay."""
    spec = scene.arm("all")
    for joint in spec.joints:
        joint.limited = mujoco.mjtLimited.mjLIMITED_FALSE
    for motor in spec.actuators:
        motor.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
    return spec.compile()


def replay(rec: Recording, m: mujoco.MjModel | None = None) -> Replay:
    m = model() if m is None else m
    d = mujoco.MjData(m)
    dt = m.opt.timestep
    motors = list(C.MOTORS["all"])
    qadr = {j: m.joint(j).qposadr[0] for j in motors + list(C.MIMIC)}
    act = [m.actuator(j).id for j in motors]
    t0 = int(min(rec.enc["t_ns"].min(), rec.cmd["t_ns"].min() if len(rec.cmd["t_ns"]) else rec.enc["t_ns"].min()))
    t_end = int(max(rec.enc["t_ns"].max(), rec.cmd["t_ns"].max() if len(rec.cmd["t_ns"]) else 0))

    q_enc, start = {}, {}
    for j in ARM_JOINTS:
        rows = rec.enc["joint"] == j
        if rows.any():
            q_enc[j] = ((rec.enc["t_ns"][rows] - t0) / 1e9, rec.deg(j, rec.enc["counts"][rows]))
            start[j] = math.radians(float(rec.to_urdf(j, q_enc[j][1][0])))
        else:
            start[j] = 0.0   # never read: an older recording, or a joint with no board
    goal = {j: start.get(j, 0.0) for j in motors}
    ramps = {j: actuator.Ramp([goal[j]], actuator.Caps(1.0, 1.0)) for j in motors}
    for j in motors:
        d.qpos[qadr[j]] = goal[j]
    for follower, (leader, ratio) in C.MIMIC.items():
        d.qpos[qadr[follower]] = ratio * d.qpos[qadr[leader]]
    mujoco.mj_forward(m, d)

    order = np.argsort(rec.cmd["t_ns"], kind="stable")
    cmd = {k: v[order] for k, v in rec.cmd.items()}
    k, n = 0, math.ceil((t_end - t0) / 1e9 / dt) + 1
    t_s = np.arange(n) * dt
    out = {j: np.empty(n) for j in ARM_JOINTS}
    ctrl = np.empty((n, len(motors)))
    pos, vel = np.zeros(len(motors)), np.zeros(len(motors))
    for step in range(n):
        now_ns = t0 + step * dt * 1e9
        while k < len(cmd["t_ns"]) and cmd["t_ns"][k] <= now_ns:
            j = str(cmd["joint"][k])
            if cmd["accepted"][k] and j in ramps:
                gear = rec.joints[j]["gear_ratio"]
                goal[j] = math.radians(float(rec.to_urdf(j, rec.deg(j, cmd["target_counts"][k]))))
                ramps[j].caps = actuator.Caps(math.radians(float(cmd["speed_rpm"][k]) * 6.0 * gear),
                                              actuator.ramp_accel(int(cmd["acc"][k]), 1.0 / gear))
            k += 1
        for i, j in enumerate(motors):
            p, v = ramps[j].step([goal[j]], dt)
            pos[i], vel[i] = p[0], v[0]
        ctrl[step] = d.ctrl[act] = actuator.servo_ctrl(pos, vel, motors)
        mujoco.mj_step(m, d)
        for j in ARM_JOINTS:
            out[j][step] = d.qpos[qadr[j]]
    q_sim = {j: rec.from_urdf(j, np.degrees(out[j])) for j in ARM_JOINTS}
    return Replay(t_s, q_sim, q_enc, t0, tuple(motors), ctrl)


def _pinned_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO / "third_party" / "robotic-arm", check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--session", required=True, type=Path)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--trial", help="a trial's folder name")
    which.add_argument("--run", help="a run's folder name under <session>/runs")
    parser.add_argument("--out", type=Path, help="default: runs/replay/<session>/<name>.npz")
    args = parser.parse_args(argv)
    rec = load_trial(args.session, args.trial) if args.trial else load_run(args.session, args.run)
    pinned = _pinned_commit()
    if rec.robotic_arm_commit and pinned and rec.robotic_arm_commit != pinned:
        print(f"warning: the session ran under robotic-arm {rec.robotic_arm_commit[:7]}, the sim is built from "
              f"{pinned[:7]}: masses or frames may differ")
    r = replay(rec)
    out = args.out or OUT / args.session.name / f"{rec.name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, t_s=r.t_s, joints=np.array(ARM_JOINTS), q_sim_deg=np.column_stack([r.q_sim[j] for j in ARM_JOINTS]),
             robotic_arm_commit=str(rec.robotic_arm_commit), sim_commit=str(pinned))
    print(f"{rec.name}: {r.t_s[-1]:.1f} s replayed in sim from its recorded commands -> {out}")
    for j, e in r.rms().items():
        print(f"  {j:15s} RMS(q_sim - q_enc) {e:7.3f} deg")


if __name__ == "__main__":
    main()
