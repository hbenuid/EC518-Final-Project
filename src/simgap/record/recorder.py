"""Record a trial on the real arm: stream a trajectory's 0xF5 targets, poll the joint's encoder, and write
docs/data.md's files, every stream on the logging PC's clock (time.time_ns()).

- cmd.npz: t_ns taken just before each 0xF5 goes out, the target in counts, the speed and acc it carried, and
  whether the board accepted it.
- enc.npz: each 0x31 read's round-trip midpoint and duration, and its counts.
- mocap.npz: the OptiTrack frames that arrived while the trial ran (simgap.mocap.logger), if a logger is given.
- meta.json: what the trial was, written last, so a trial without one is incomplete (an interrupted run).

Raw values only: degrees, zeros and every derived quantity are recomputed from these plus session.json.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from robotic_arm import Arm
from robotic_arm.motor_driver import decode_version

from simgap.record.trajectories import Trajectory, Trial
from simgap.robot.arm import LIMITS, Session

REPO = Path(__file__).resolve().parents[3]
SETTLE_TOL_DEG = 0.2     # a joint brought to its start must read this close to it ...
STILL_DEG = 0.02         # ... and move less than this between two reads
OFF_TARGET_DEG = 1.0     # further than this when it stops: its coordinate has drifted (robotic-arm's dashboard notes)
READ_TIMEOUT_S = 0.05    # an encoder read not answered this fast is a missed sample


@dataclass
class TrialLog:
    cmd_t_ns: list[int] = field(default_factory=list)
    cmd_counts: list[int] = field(default_factory=list)
    cmd_rpm: list[int] = field(default_factory=list)
    cmd_acc: list[int] = field(default_factory=list)
    cmd_ok: list[bool] = field(default_factory=list)
    enc_t_ns: list[int] = field(default_factory=list)
    enc_rtt_ns: list[int] = field(default_factory=list)
    enc_counts: list[int] = field(default_factory=list)
    skipped: int = 0          # streamed targets passed over because the loop fell behind
    missed_reads: int = 0
    mocap: dict[str, np.ndarray] | None = None


def read(arm: Arm, joint: str) -> tuple[int, int, int] | None:
    """One 0x31 read: (midpoint t_ns, round trip ns, counts), or None if the board did not answer in time.

    The reply's receive timestamp is python-can's (slcan: time.time() when the adapter's line is parsed; socketcan:
    the kernel's), on the same clock as time.time_ns(). If it falls outside the request's window, the time the call
    returned stands in for it.
    """
    sent = time.time_ns()
    sample = arm.read_positions([joint], timeout=READ_TIMEOUT_S).get(joint)
    back = time.time_ns()
    if sample is None:
        return None
    received = round(sample.timestamp * 1e9)
    if not sent <= received <= back:
        received = back
    return (sent + received) // 2, received - sent, sample.counts


def move_to(arm: Arm, sessions: dict[str, Session], targets: dict[str, float], timeout_s: float = 30.0) -> None:
    """Bring each joint to its target at the session caps, one joint after another, and wait until it is there and
    still. Raises RuntimeError if one does not get there."""
    for name, deg in targets.items():
        s = sessions[name]
        if not s.box[0] <= deg <= s.box[1]:
            raise ValueError(f"{name}: {deg} deg is outside the safe box {s.box}")
        ok = arm.move_joints({name: deg}, speed_dps=s.speed_dps, acc=s.acc, limits={name: s.limits()})
        if not ok.get(name):
            raise RuntimeError(f"{name}: the board refused the move to {deg} deg")
        deadline = time.monotonic() + timeout_s
        last = None
        while True:
            sample = arm.read_positions([name], timeout=0.2).get(name)
            if sample is not None:
                if last is not None and abs(sample.deg - last) < STILL_DEG:
                    if abs(sample.deg - deg) <= SETTLE_TOL_DEG:
                        break
                    if abs(sample.deg - deg) > OFF_TARGET_DEG:
                        raise RuntimeError(f"{name} stopped at {sample.deg:.2f} deg, not {deg} deg: its coordinate "
                                           "may have drifted (home it, or Set zero, in the dashboard)")
                last = sample.deg
            if time.monotonic() > deadline:
                raise RuntimeError(f"{name} did not settle at {deg} deg in {timeout_s} s")
            time.sleep(0.05)


def run(arm: Arm, session: Session, traj: Trajectory, poll_hz: float, mocap=None) -> TrialLog:
    """Record `traj` on its joint, which must already stand at its start. Every target is checked against the safe
    box and the caps before the first is sent."""
    joint = arm.joints[traj.joint]
    speed = session.speed_dps if traj.speed_dps is None else min(traj.speed_dps, session.speed_dps)
    limits = session.limits()
    frames = [joint.check_move(session.clamp(d), speed, session.acc, limits) for d in traj.targets_deg]
    times = np.asarray(traj.times_s)
    log = TrialLog()
    period = 1.0 / poll_hz
    if mocap is not None:
        mocap.begin()
    try:
        t0 = time.monotonic()
        i, tick = 0, 0
        while (elapsed := time.monotonic() - t0) < traj.duration_s:
            if i < len(times) and times[i] <= elapsed:
                due = int(np.searchsorted(times, elapsed, side="right")) - 1
                log.skipped += due - i
                i = due
                counts, rpm = frames[i]
                log.cmd_t_ns.append(time.time_ns())
                ok = arm.move_joints({traj.joint: session.clamp(float(traj.targets_deg[i]))}, speed_dps=speed,
                                     acc=session.acc, limits={traj.joint: limits})
                log.cmd_counts.append(counts)
                log.cmd_rpm.append(rpm)
                log.cmd_acc.append(session.acc)
                log.cmd_ok.append(bool(ok.get(traj.joint)))
                i += 1
            sample = read(arm, traj.joint)
            if sample is None:
                log.missed_reads += 1
            else:
                log.enc_t_ns.append(sample[0])
                log.enc_rtt_ns.append(sample[1])
                log.enc_counts.append(sample[2])
            tick += 1
            wait = t0 + tick * period - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                tick = int((time.monotonic() - t0) / period)   # behind: poll as fast as the bus allows
    finally:
        if mocap is not None:
            log.mocap = mocap.end()
    return log


def save(trial_dir: Path, trial: Trial, log: TrialLog, session: Session, arm: Arm, extra: dict | None = None) -> None:
    """Write the trial's files into `trial_dir` (via a temporary directory, so a trial is all there or not at all)."""
    tmp = trial_dir.with_name(trial_dir.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    joint = trial.trajectory.joint
    n_cmd, n_enc = len(log.cmd_t_ns), len(log.enc_t_ns)
    np.savez(tmp / "cmd.npz", t_ns=np.array(log.cmd_t_ns, np.int64), joint=np.array([joint] * n_cmd),
             target_counts=np.array(log.cmd_counts, np.int64), speed_rpm=np.array(log.cmd_rpm, np.int32),
             acc=np.array(log.cmd_acc, np.int32), accepted=np.array(log.cmd_ok, bool))
    np.savez(tmp / "enc.npz", t_ns=np.array(log.enc_t_ns, np.int64), rtt_ns=np.array(log.enc_rtt_ns, np.int64),
             joint=np.array([joint] * n_enc), counts=np.array(log.enc_counts, np.int64))
    if log.mocap is not None:
        np.savez(tmp / "mocap.npz", **log.mocap)
    traj = trial.trajectory
    j = arm.joints[joint]
    span_s = (log.enc_t_ns[-1] - log.enc_t_ns[0]) / 1e9 if n_enc > 1 else 0.0
    meta = {
        "experiment": "E1",
        "method": "driver",          # the MKS driver's own position mode: no policy, no correction (M0's controller)
        "joint": joint,
        "trajectory": {"name": traj.name, "kind": traj.kind, "params": traj.params, "start_deg": traj.start_deg,
                       "targets_deg": [float(x) for x in traj.targets_deg], "times_s": [float(x) for x in traj.times_s],
                       "duration_s": traj.duration_s},
        "split": traj.split,
        "rep": trial.rep,
        "hold": {"name": trial.hold_name, "pose_deg": trial.hold},
        "session_caps": asdict(session),
        "joint_map": {"can_id": j.config.can_id, "gear_ratio": j.config.gear_ratio, "sign": j.config.sign,
                      "zero_deg": j.zero_deg},
        "recorded": {"commands": n_cmd, "rejected": n_cmd - sum(log.cmd_ok), "skipped_targets": log.skipped,
                     "encoder_reads": n_enc, "missed_reads": log.missed_reads,
                     "read_rate_hz": round((n_enc - 1) / span_s, 1) if span_s else None,
                     "rtt_ms_median": float(np.median(log.enc_rtt_ns) / 1e6) if n_enc else None,
                     "mocap_rows": None if log.mocap is None else len(log.mocap["t_ns"])},
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        **(extra or {}),
    }
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    shutil.rmtree(trial_dir, ignore_errors=True)
    tmp.rename(trial_dir)


def done(trial_dir: Path) -> bool:
    return (trial_dir / "meta.json").exists()


def _git(*args: str, cwd: Path = REPO) -> str:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def new_session(path: Path, people: list[str], arm: Arm | None, dry_run: bool, notes: str = "") -> dict:
    """Write `path`/session.json, if it is not there yet: the joint map, the arm's saved settings, the configs this
    session runs under, both repos' commits, and each board's firmware (read over the bus unless dry_run)."""
    from robotic_arm.settings import DEFAULT_PATH as ARM_SETTINGS

    from simgap.record.trajectories import CONFIG

    file = path / "session.json"
    if file.exists():
        return json.loads(file.read_text())
    path.mkdir(parents=True, exist_ok=True)
    firmware = {}
    if arm is not None and not dry_run:
        for joint in arm.mapped:
            reply = joint.board.request(bytes([0x40]), timeout=0.3)
            version = None if reply is None else decode_version(reply)
            firmware[joint.name] = None if version is None else version.firmware_text
    session = {
        "name": path.name,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "people": people,
        "dry_run": dry_run,
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "robotic_arm_commit": _git("rev-parse", "HEAD", cwd=REPO / "third_party" / "robotic-arm"),
        "joints": [] if arm is None else [
            {"name": j.name, "can_id": j.config.can_id, "gear_ratio": j.config.gear_ratio, "sign": j.config.sign,
             "zero_deg": j.zero_deg} for j in arm.joints.values()],
        "arm_settings": json.loads(Path(ARM_SETTINGS).read_text()),
        "firmware": firmware,
        "limits_toml": LIMITS.read_text(),
        "e1_toml": CONFIG.read_text(),
        "clock": "CLOCK_REALTIME via time.time_ns(); check `chronyc tracking` (Linux) before recording (docs/data.md)",
        "notes": notes,
    }
    file.write_text(json.dumps(session, indent=1) + "\n")
    return session


def add_to_session(path: Path, key: str, value) -> None:
    """Add or replace one entry of session.json: the mocap server's info, the sync offsets, a note."""
    file = path / "session.json"
    session = json.loads(file.read_text())
    session[key] = value
    file.write_text(json.dumps(session, indent=1) + "\n")
