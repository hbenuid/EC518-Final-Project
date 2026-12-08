"""Record a trial on the real arm: stream a trajectory's 0xF5 targets, poll the joint's encoder, and write
docs/data.md's files, every stream on the logging PC's clock (time.time_ns()).

- cmd.npz: t_ns taken just before each 0xF5 goes out, its joint, the target in counts, the speed and acc it carried,
  and whether the board accepted it.
- enc.npz: each 0x31 read's round-trip midpoint and duration, its joint, and its counts. A trial of several joints
  (a Motion) reads them in one batch. Every mapped joint is also read once just before the first command and once
  after the last, so the joints held still are on record too: with cmd.npz and session.json, the trial can be
  replayed in sim from its files alone (simgap.record.replay).
- mocap.npz: the OptiTrack frames that arrived while the trial ran (simgap.mocap.logger), if a logger is given.
- meta.json: what the trial was, written last, so a trial without one is incomplete (an interrupted run).

Raw values only: degrees, zeros and every derived quantity are recomputed from these plus session.json.

A run stops within one poll (or 50 ms while moving into position) of its `stop` event being set: Stopped is raised,
and `simgap.robot.arm.connect` sends 0xF7 to every board.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from robotic_arm import Arm
from robotic_arm.motor_driver import decode_version

from simgap.record.trajectories import Motion, Trajectory, Trial
from simgap.robot.arm import Session

REPO = Path(__file__).resolve().parents[3]
SETTLE_TOL_DEG = 0.2     # a joint brought to its start must read this close to it ...
STILL_DEG = 0.02         # ... and move less than this between two reads
OFF_TARGET_DEG = 1.0     # further than this when it stops: its coordinate has drifted (robotic-arm's dashboard notes)
READ_TIMEOUT_S = 0.05    # an encoder read not answered this fast is a missed sample
SILENT_S = 0.25          # a polled board that answers nothing for this long has stopped: the run stops (Dec 7, the
                         # shoulder's ground wire fell out mid-run and the window kept going 11 s on its last reading)


class Stopped(Exception):
    """The user stopped the run (the window's STOP, or closing it), or the window's live guard did: `connect` then
    sends 0xF7 to every board."""


class BoardSilent(RuntimeError):
    """A board being polled answered nothing for SILENT_S: its power or its cable, most likely. `connect` then sends
    0xF7 to every board."""


class Silence:
    """When each polled joint last answered; `check` raises BoardSilent once one has said nothing for SILENT_S."""

    def __init__(self, joints: Sequence[str]):
        now = time.monotonic()
        self.last = {j: now for j in joints}

    def heard(self, joints) -> None:
        now = time.monotonic()
        for j in joints:
            self.last[j] = now

    def check(self) -> None:
        now = time.monotonic()
        silent = [j for j, t in self.last.items() if now - t > SILENT_S]
        if silent:
            raise BoardSilent(f"{', '.join(silent)} answered nothing for {SILENT_S:g} s: check its power and cable")


@dataclass
class TrialLog:
    """What a trial sent and read, one row per frame; `*_joint` names each row's joint."""

    cmd_t_ns: list[int] = field(default_factory=list)
    cmd_joint: list[str] = field(default_factory=list)
    cmd_counts: list[int] = field(default_factory=list)
    cmd_rpm: list[int] = field(default_factory=list)
    cmd_acc: list[int] = field(default_factory=list)
    cmd_ok: list[bool] = field(default_factory=list)
    enc_t_ns: list[int] = field(default_factory=list)
    enc_rtt_ns: list[int] = field(default_factory=list)
    enc_joint: list[str] = field(default_factory=list)
    enc_counts: list[int] = field(default_factory=list)
    skipped: int = 0          # streamed targets passed over because the loop fell behind
    missed_reads: int = 0     # joint reads not answered in time
    mocap: dict[str, np.ndarray] | None = None


def read(arm: Arm, joints: Sequence[str]) -> tuple[list[tuple[str, int, int, int, float]], list[str]]:
    """One batched 0x31 read of `joints`: (joint, midpoint t_ns, round trip ns, counts, degrees) for each that
    answered in time, and the joints that did not.

    A reply's receive timestamp is python-can's (slcan: time.time() when the adapter's line is parsed; socketcan:
    the kernel's), on the same clock as time.time_ns(). If it falls outside the request's window, the time the call
    returned stands in for it.
    """
    sent = time.time_ns()
    samples = arm.read_positions(list(joints), timeout=READ_TIMEOUT_S)
    back = time.time_ns()
    rows = []
    for j in joints:
        sample = samples.get(j)
        if sample is None:
            continue
        received = round(sample.timestamp * 1e9)
        if not sent <= received <= back:
            received = back
        rows.append((j, (sent + received) // 2, received - sent, sample.counts, sample.deg))
    return rows, [j for j in joints if j not in samples]


def _check(stop: threading.Event | None) -> None:
    if stop is not None and stop.is_set():
        raise Stopped("stopped by the user")


def _command(arm: Arm, log: TrialLog | None, sessions: dict[str, Session], goal: dict[str, float],
             speeds: dict[str, float], acc: int) -> dict[str, bool]:
    """0xF5 to each joint of `goal` (one ramp `acc` for all), logged as sent: one row per joint, stamped just before
    the frames go out."""
    t_ns = time.time_ns()
    ok = arm.move_joints(goal, speed_dps=speeds, acc=acc, limits={j: sessions[j].limits() for j in goal})
    if log is not None:
        for j, deg in goal.items():
            counts, rpm = arm.joints[j].check_move(deg, speeds[j], acc, sessions[j].limits())
            log.cmd_t_ns.append(t_ns)
            log.cmd_joint.append(j)
            log.cmd_counts.append(counts)
            log.cmd_rpm.append(rpm)
            log.cmd_acc.append(acc)
            log.cmd_ok.append(bool(ok.get(j)))
    return ok


def _read_into(arm: Arm, log: TrialLog | None, joints: Sequence[str],
               on_sample: Callable[[str, float], None] | None = None) -> dict[str, float]:
    """One batched read of `joints`, logged; returns the degrees of those that answered."""
    rows, missed = read(arm, joints)
    if log is not None:
        log.missed_reads += len(missed)
    out = {}
    for j, t_ns, rtt, counts, deg in rows:
        if log is not None:
            log.enc_t_ns.append(t_ns)
            log.enc_rtt_ns.append(rtt)
            log.enc_joint.append(j)
            log.enc_counts.append(counts)
        if on_sample is not None:
            on_sample(j, deg)
        out[j] = deg
    return out


def snapshot(arm: Arm, log: TrialLog | None, on_sample: Callable[[str, float], None] | None = None) -> None:
    """Every mapped joint read once, into `log`: the held joints' angles go on record with the moving ones'."""
    _read_into(arm, log, [j.name for j in arm.mapped], on_sample)


def move_to(arm: Arm, sessions: dict[str, Session], targets: dict[str, float], timeout_s: float = 60.0,
            stop: threading.Event | None = None, on_sample: Callable[[str, float], None] | None = None,
            log: TrialLog | None = None) -> None:
    """Bring each joint to its target at the dashboard's speed and ramp, one joint after another in the order
    given (simgap.record.safety checked it), and wait until it is there and still. Raises RuntimeError if one does
    not get there, Stopped within 50 ms of `stop` being set. `on_sample(joint, deg)` sees every reading, and `log`,
    if given, gets every command and reading (with a reading of every joint before and after)."""
    snapshot(arm, log, on_sample)
    for name, deg in targets.items():
        _check(stop)
        s = sessions[name]
        if not s.box[0] <= deg <= s.box[1]:
            raise ValueError(f"{name}: {deg} deg is outside the dashboard's limits {s.box}")
        ok = _command(arm, log, sessions, {name: deg}, {name: s.speed_dps}, s.acc)
        if not ok.get(name):
            raise RuntimeError(f"{name}: the board refused the move to {deg} deg")
        deadline = time.monotonic() + timeout_s
        last = None
        silence = Silence([name])
        while True:
            _check(stop)
            at = _read_into(arm, log, [name], on_sample).get(name)
            if at is not None:
                silence.heard([name])
            silence.check()
            if at is not None:
                if last is not None and abs(at - last) < STILL_DEG:
                    if abs(at - deg) <= SETTLE_TOL_DEG:
                        break
                    if abs(at - deg) > OFF_TARGET_DEG:
                        raise RuntimeError(f"{name} stopped at {at:.2f} deg, not {deg} deg: its coordinate "
                                           "may have drifted (home it, or Set zero, in the dashboard)")
                last = at
            if time.monotonic() > deadline:
                raise RuntimeError(f"{name} did not settle at {deg} deg in {timeout_s} s")
            time.sleep(0.05)
    snapshot(arm, log, on_sample)


def stream(arm: Arm, sessions: dict[str, Session], joints: Sequence[str], times_s, targets_deg, speeds: dict[str, float],
           duration_s: float, poll_hz: float, mocap=None, stop: threading.Event | None = None,
           on_sample: Callable[[str, float], None] | None = None) -> TrialLog:
    """Send each of `joints` its column of `targets_deg[i]` at `times_s[i]` (0xF5 at its speed and its saved ramp)
    and read their encoders, batched, poll_hz times a second, for `duration_s`. The joints must stand at their
    start. Every target is checked against the dashboard's limits, speed and ramp before the first is sent."""
    targets = np.asarray(targets_deg, dtype=float).reshape(len(times_s), len(joints))
    for k, j in enumerate(joints):
        s = sessions[j]
        for d in targets[:, k]:
            arm.joints[j].check_move(s.clamp(float(d)), speeds[j], s.acc, s.limits())   # LimitError: nothing sent
    groups: dict[int, list[str]] = {}
    for j in joints:
        groups.setdefault(sessions[j].acc, []).append(j)
    times = np.asarray(times_s)
    log = TrialLog()
    period = 1.0 / poll_hz
    if mocap is not None:
        mocap.begin()
    silence = Silence(joints)
    try:
        snapshot(arm, log, on_sample)
        t0 = time.monotonic()
        i, tick = 0, 0
        while (elapsed := time.monotonic() - t0) < duration_s:
            _check(stop)
            if i < len(times) and times[i] <= elapsed:
                due = int(np.searchsorted(times, elapsed, side="right")) - 1
                log.skipped += due - i
                i = due
                for acc, group in groups.items():
                    goal = {j: sessions[j].clamp(float(targets[i, joints.index(j)])) for j in group}
                    _command(arm, log, sessions, goal, {j: speeds[j] for j in group}, acc)
                i += 1
            silence.heard(_read_into(arm, log, joints, on_sample))
            silence.check()
            tick += 1
            wait = t0 + tick * period - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                tick = int((time.monotonic() - t0) / period)   # behind: poll as fast as the bus allows
        snapshot(arm, log, on_sample)
    finally:
        if mocap is not None:
            log.mocap = mocap.end()
    return log


def run(arm: Arm, session: Session, traj: Trajectory, poll_hz: float, mocap=None, stop: threading.Event | None = None,
        on_sample: Callable[[str, float], None] | None = None) -> TrialLog:
    """Record `traj` on its joint, which must already stand at its start."""
    speed = session.speed_dps if traj.speed_dps is None else min(traj.speed_dps, session.speed_dps)
    return stream(arm, {traj.joint: session}, (traj.joint,), traj.times_s, traj.targets_deg, {traj.joint: speed},
                  traj.duration_s, poll_hz, mocap, stop, on_sample)


def run_motion(arm: Arm, sessions: dict[str, Session], motion: Motion, poll_hz: float, mocap=None,
               stop: threading.Event | None = None, on_sample: Callable[[str, float], None] | None = None) -> TrialLog:
    """Record a Motion (several joints at once), its joints standing at its start."""
    return stream(arm, sessions, motion.joints, motion.times_s, motion.targets_deg,
                  {j: sessions[j].speed_dps for j in motion.joints}, motion.duration_s, poll_hz, mocap, stop, on_sample)


def save(trial_dir: Path, trial: Trial, log: TrialLog, sessions: Session | dict[str, Session], arm: Arm,
         extra: dict | None = None) -> None:
    """Write the trial's files into `trial_dir` (via a temporary directory, so a trial is all there or not at all)."""
    tmp = trial_dir.with_name(trial_dir.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    traj = trial.trajectory
    joints = list(traj.joints) if isinstance(traj, Motion) else [traj.joint]
    if isinstance(sessions, Session):
        sessions = {sessions.joint: sessions}
    n_cmd, n_enc = len(log.cmd_t_ns), len(log.enc_t_ns)
    cmd, enc = arrays(log)
    save_arrays(tmp / "cmd.npz", cmd)
    save_arrays(tmp / "enc.npz", enc)
    if log.mocap is not None:
        save_arrays(tmp / "mocap.npz", log.mocap)
    if isinstance(traj, Motion):
        trajectory = {"name": traj.name, "kind": traj.kind, "params": traj.params, "joints": list(traj.joints),
                      "start_deg": traj.start, "box_deg": {j: list(b) for j, b in traj.box.items()},
                      "targets_deg": traj.targets_deg.tolist(), "times_s": [float(x) for x in traj.times_s],
                      "duration_s": traj.duration_s}
    else:
        trajectory = {"name": traj.name, "kind": traj.kind, "params": traj.params, "start_deg": traj.start_deg,
                      "targets_deg": [float(x) for x in traj.targets_deg], "times_s": [float(x) for x in traj.times_s],
                      "duration_s": traj.duration_s}
    meta = {
        "experiment": "E1",
        "method": "driver",          # the MKS driver's own position mode: no policy, no correction (M0's controller)
        "joint": "all" if isinstance(traj, Motion) else traj.joint,
        "joints": joints,
        "trajectory": trajectory,
        "split": traj.split,
        "rep": trial.rep,
        "hold": {"name": trial.hold_name, "pose_deg": trial.hold},
        "session_caps": {j: asdict(sessions[j]) for j in joints},
        "joint_map": {j: {"can_id": arm.joints[j].config.can_id, "gear_ratio": arm.joints[j].config.gear_ratio,
                          "sign": arm.joints[j].config.sign, "zero_deg": arm.joints[j].zero_deg} for j in joints},
        "recorded": {"commands": n_cmd, "rejected": n_cmd - sum(log.cmd_ok), "skipped_targets": log.skipped,
                     "encoder_reads": n_enc, "missed_reads": log.missed_reads,
                     "read_rate_hz": round(read_rate(log, joints), 1),
                     "rtt_ms_median": float(np.median(log.enc_rtt_ns) / 1e6) if n_enc else None,
                     "mocap_rows": None if log.mocap is None else len(log.mocap["t_ns"])},
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        **(extra or {}),
    }
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    shutil.rmtree(trial_dir, ignore_errors=True)
    tmp.rename(trial_dir)


def read_rate(log: TrialLog, joints: Sequence[str]) -> float:
    """Reads a second of each of `joints` (the ones that moved), over the trial."""
    t = np.array([t for t, j in zip(log.enc_t_ns, log.enc_joint, strict=True) if j == joints[0]])
    return (len(t) - 1) / ((t[-1] - t[0]) / 1e9) if len(t) > 1 and t[-1] > t[0] else 0.0


def save_arrays(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """`np.savez(path, **arrays)`. numpy's own default, allow_pickle=True, is given by name: otherwise a type checker
    matches the `**arrays` against it."""
    np.savez(path, allow_pickle=True, **arrays)


def arrays(log: TrialLog) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """A log's commands and readings as docs/data.md's cmd.npz and enc.npz columns."""
    cmd = {"t_ns": np.array(log.cmd_t_ns, np.int64), "joint": np.array(log.cmd_joint, dtype=str),
           "target_counts": np.array(log.cmd_counts, np.int64), "speed_rpm": np.array(log.cmd_rpm, np.int32),
           "acc": np.array(log.cmd_acc, np.int32), "accepted": np.array(log.cmd_ok, bool)}
    enc = {"t_ns": np.array(log.enc_t_ns, np.int64), "rtt_ns": np.array(log.enc_rtt_ns, np.int64),
           "joint": np.array(log.enc_joint, dtype=str), "counts": np.array(log.enc_counts, np.int64)}
    return cmd, enc


def write_run(run_dir: Path, route: dict, moves: TrialLog) -> None:
    """A run's own record, rewritten after every step so a stopped run keeps it: route.json (every step in order,
    when it started and ended, and whether it finished) and moves.npz (the moves into position: their commands and
    readings, cmd_* and enc_* as in a trial's files). With the trials' files they replay the whole run."""
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd, enc = arrays(moves)
    tmp = run_dir / "moves.tmp.npz"
    save_arrays(tmp, {f"cmd_{k}": v for k, v in cmd.items()} | {f"enc_{k}": v for k, v in enc.items()})
    tmp.replace(run_dir / "moves.npz")
    tmp = run_dir / "route.tmp.json"
    tmp.write_text(json.dumps(route, indent=1) + "\n")
    tmp.replace(run_dir / "route.json")


def done(trial_dir: Path) -> bool:
    return (trial_dir / "meta.json").exists()


def _git(*args: str, cwd: Path = REPO) -> str:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def data_root() -> Path:
    """Where sessions are recorded: the main checkout's data/, also when this code runs from a git worktree of it
    (e.g. ../EC518-policy-loop), so every recording lands in one place (docs/data.md). This repo's data/ without git."""
    common = _git("rev-parse", "--path-format=absolute", "--git-common-dir")
    return Path(common).parent / "data" if common != "unknown" else REPO / "data"


def todays_session(tag: str) -> Path:
    """Today's session folder for an experiment: <data_root>/YYYY-MM-DD_<tag> (docs/data.md)."""
    return data_root() / f"{datetime.now().date().isoformat()}_{tag}"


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
