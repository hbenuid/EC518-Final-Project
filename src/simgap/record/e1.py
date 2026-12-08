"""E1 on the real arm: plan, check and record the trials of configs/e1.toml (docs/experiments.md).

The recording window (`simgap.record.app`, outdated since Dec 8: sessions run from `simgap.record.window`, which records
the rest and the sync moves too) previews a run, then runs it with a STOP. These are the same steps from a terminal:

    uv run python -m simgap.record.e1 plan --joint base_yaw                  # the route, its time, checked in sim
    uv run python -m simgap.record.e1 run --session data/2026-12-08_e1 --joint base_yaw --dry-run
    uv run python -m simgap.record.e1 rest --session data/2026-12-08_e1     # the noise floor (mocap)
    uv run python -m simgap.record.e1 sync --session data/2026-12-08_e1     # the sync move, at the start and the end
    uv run python -m simgap.record.e1 run --session data/2026-12-08_e1 --joint base_yaw --only sin10
    uv run python -m simgap.record.e1 run --session data/2026-12-08_e1 --joint shoulder_pitch --hold loaded
    uv run python -m simgap.record.e1 run --session data/2026-12-08_e1 --joint all   # all three joints at once

Every move keeps the dashboard's saved limits, speed and ramp (simgap.robot.arm), and a run is one checked
route (simgap.record.safety): from where the arm stands, through every trial, back to where it started, every pose
off the table and off the arm itself. A route with any problem moves nothing.

Before a session: power on, home every joint in robotic-arm's dashboard, leave the arm at its preset, close the
dashboard (one program on the CAN adapter). A run reads where the arm stands, checks the route from there, asks
before anything moves, skips trials already recorded (rerun after a stop to carry on), and on Ctrl+C, STOP or any
error sends 0xF7 to every board. --dry-run drives simulated boards, starting at the preset.
"""

from __future__ import annotations

import argparse
import math
import threading
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path

import numpy as np

from simgap.record import recorder, safety
from simgap.record import trajectories as T
from simgap.robot import arm as robot
from simgap.sim import clearance

DRIVEN = ("base_yaw", "shoulder_pitch", "elbow_pitch")
EVERY = ("every", "every-hops", "every-wander")   # all six joints at once: hops and wander, or one of them
CHOICES = (*DRIVEN, "all", *EVERY)
SETTLE_S = 0.5      # a move into position, after it stops: the recorder waits for the joint to read still
FRAME_DT = 0.02     # the preview's time step


def sessions_for(arm=None) -> dict[str, robot.Session]:
    """Every arm joint's limits, speed and ramp, from the dashboard: the wrist's too, which the every-joint set moves."""
    return {j: robot.session(j, arm) for j in safety.ARM_JOINTS}


def moving_for(what: str) -> tuple[str, ...]:
    """The joints a selection moves: all six for the every-joint set, the driven three otherwise."""
    return safety.ARM_JOINTS if what in EVERY else DRIVEN


def trials_for(joint: str, hold: str | None, sessions: dict[str, robot.Session], cfg: dict) -> list[T.Trial]:
    """A joint's E1 trials; with "all" the all-joints set (the three driven joints at once); with "every" the
    every-joint set (all six), or "every-hops" / "every-wander" for one kind of it."""
    if joint == "all" or joint in EVERY:
        section = "all" if joint == "all" else "every"
        kinds = (joint.split("-")[1],) if "-" in joint else ("hops", "wander")
        moved = {j: s for j, s in sessions.items() if j in cfg[section]["box"]}
        return T.plan_all({j: s.speed_dps for j, s in moved.items()}, {j: s.accel_dps2 for j, s in moved.items()},
                          {j: s.box for j, s in moved.items()}, cfg, section, kinds)
    s = sessions[joint]
    return T.plan(joint, s.speed_dps, s.accel_dps2, s.box, cfg, hold)


def session_trial(kind: str, cfg: dict) -> T.Trial:
    """The sync move or the rest, on base_yaw in its default hold."""
    base = cfg["joint"]["base_yaw"]["holds"]["default"]
    pose = {k: float(v) for k, v in base["pose"].items()}
    start = float(base["starts_deg"][1])
    if kind == "sync":
        sy = cfg["sync"]
        traj = T.sync(sy["joint"], start, sy["step_deg"], sy["hold_s"], cfg["settle_s"])
    else:
        traj = T.rest("base_yaw", cfg["rest"]["duration_s"])
    return T.Trial(kind, traj, "default", pose, 0)


def session_trials(kind: str, cfg: dict, session_dir: Path | None) -> list[T.Trial]:
    """The next sync or rest of a session: numbered after those it already has."""
    trial = session_trial(kind, cfg)
    n = 1
    while session_dir is not None and recorder.done(session_dir / f"{kind}_r{n}"):
        n += 1
    return [T.Trial(f"{kind}_r{n}", trial.trajectory, trial.hold_name, trial.hold, n)]


def pick(trials: list[T.Trial], only: str | None = None, first_rep: bool = False) -> list[T.Trial]:
    if only:
        trials = [t for t in trials if only in t.name]
    if first_rep:
        trials = [t for t in trials if t.rep <= 1]
    return trials


def step_time(step: safety.Move | safety.Run, sessions: dict[str, robot.Session]) -> float:
    if isinstance(step, safety.Run):
        return step.trial.trajectory.duration_s + 1.0   # saving the trial
    s = sessions[step.joint]
    return T.move_time(step.to_deg - step.pose[step.joint], s.speed_dps, s.accel_dps2) + SETTLE_S


def route_lines(checked: safety.Checked, sessions: dict[str, robot.Session]) -> list[str]:
    lines, total = [], 0.0
    for i, step in enumerate(checked.steps):
        t = step_time(step, sessions)
        total += t
        r, load = checked.closest[i], checked.load[i]
        what = f"{step.trial.trajectory.split:7s}" if isinstance(step, safety.Run) else "       "
        lines.append(f"  {step.name:44s} {what} {t:6.1f} s   lowest {r.floor_link.removesuffix('_link'):11s} "
                     f"{r.floor_m * 100:5.1f} cm   closest pair {r.gap_m * 1000:4.0f} mm   load {load:4.0%}")
    lines.append(f"{len(checked.steps)} steps, about {total / 60:.1f} min. Every pose was checked with each moving "
                 f"joint {clearance.SLACK_DEG:g} deg either side too; lowest and closest are the worst of those.")
    if checked.problems:
        lines.append("CHECK FAILED, nothing may move:\n  " + "\n  ".join(checked.problems))
    else:
        lines.append("check passed: every pose inside the dashboard's limits, held with torque to spare, at least "
                     f"{clearance.FLOOR_M * 100:g} cm off the table and {clearance.GAP_M * 1000:g} mm between parts")
    return lines


def caps_line(sessions: dict[str, robot.Session]) -> str:
    return "\n".join(f"  {j}: limits {s.box[0]:g}..{s.box[1]:g}, speed {s.speed_dps:g} deg/s (no move faster), "
                     f"ramp acc {s.acc} ({s.accel_dps2:.1f} deg/s^2)" for j, s in sessions.items())


def frames(checked: safety.Checked, sessions: dict[str, robot.Session]) -> Iterator[tuple[float, int, float, dict]]:
    """(time from the start, step index, time into the step, the arm's pose) every FRAME_DT, as the drivers' ramps
    would move it: each target ramped at the dashboard's speed and acc (simgap.sim.actuator.Ramp, in degrees)."""
    from simgap.sim.actuator import Caps, Ramp

    t = 0.0
    for i, step in enumerate(checked.steps):
        pose = dict(step.pose)
        if isinstance(step, safety.Move):
            s = sessions[step.joint]
            ramp = Ramp([pose[step.joint]], Caps(s.speed_dps, s.accel_dps2))
            k = 0
            while True:
                pos, vel = ramp.step([step.to_deg], FRAME_DT)
                pose[step.joint] = float(pos[0])
                yield t + k * FRAME_DT, i, k * FRAME_DT, dict(pose)
                k += 1
                if pos[0] == step.to_deg and vel[0] == 0.0:
                    break
            for _ in range(round(SETTLE_S / FRAME_DT)):
                yield t + k * FRAME_DT, i, k * FRAME_DT, dict(pose)
                k += 1
            t += k * FRAME_DT
            continue
        traj = step.trial.trajectory
        if isinstance(traj, T.Motion):
            joints, targets = list(traj.joints), traj.targets_deg
        else:
            joints, targets = [traj.joint], np.asarray(traj.targets_deg).reshape(-1, 1)
        cap = getattr(traj, "speed_dps", None)   # a one-joint trajectory's own speed cap, if it has one
        speed = [sessions[j].speed_dps if cap is None else min(cap, sessions[j].speed_dps) for j in joints]
        ramp = Ramp([pose[j] for j in joints], Caps(np.array(speed), np.array([sessions[j].accel_dps2 for j in joints])))
        goal = np.array([pose[j] for j in joints])
        n = round(traj.duration_s / FRAME_DT)
        for k in range(n):
            tk = k * FRAME_DT
            row = int(np.searchsorted(traj.times_s, tk, side="right")) - 1
            if row >= 0:
                goal = targets[row]
            pos, _ = ramp.step(goal, FRAME_DT)
            for j, value in zip(joints, pos, strict=True):
                pose[j] = float(value)
            yield t + tk, i, tk, dict(pose)
        t += n * FRAME_DT


def execute(arm, sessions: dict[str, robot.Session], checked: safety.Checked, session_dir: Path, cfg: dict,
            mocap=None, stop: threading.Event | None = None, on_sample: Callable[[str, float], None] | None = None,
            on_step: Callable[[int], None] | None = None, say: Callable[[str], None] = print,
            dry_run: bool = False, on_saved: Callable[[str], None] | None = None) -> None:
    """Run a checked route on the arm, recording each trial into `session_dir`. Refuses a route with problems.
    `on_step(i)` is told as each step starts, `on_saved(name)` as each trial's files are written."""
    if checked.problems:
        raise RuntimeError("the route failed its check: nothing moves")
    run_dir = session_dir / "runs" / time.strftime("%Y-%m-%dT%H-%M-%S")
    moves = recorder.TrialLog()
    route = {"started_at": datetime.now().astimezone().isoformat(timespec="seconds"), "dry_run": dry_run,
             "steps": []}
    for i, step in enumerate(checked.steps):
        if on_step is not None:
            on_step(i)
        entry: dict[str, object] = {"index": i, "kind": "move" if isinstance(step, safety.Move) else "trial", "name": step.name,
                 "pose_deg": step.pose, "t_start_ns": time.time_ns(), "t_end_ns": None, "done": False}
        if isinstance(step, safety.Move):
            entry |= {"joint": step.joint, "to_deg": step.to_deg}
        else:
            entry["trial"] = step.trial.name
        route["steps"].append(entry)
        try:
            if isinstance(step, safety.Move):
                recorder.move_to(arm, sessions, {step.joint: step.to_deg}, stop=stop, on_sample=on_sample, log=moves)
            else:
                _record_trial(arm, sessions, step.trial, session_dir, cfg, mocap, stop, on_sample, say, dry_run)
                if on_saved is not None:
                    on_saved(step.trial.name)
            entry["done"] = True
        finally:
            entry["t_end_ns"] = time.time_ns()
            recorder.write_run(run_dir, route, moves)


def _record_trial(arm, sessions, trial: T.Trial, session_dir: Path, cfg: dict, mocap, stop, on_sample, say,
                  dry_run: bool) -> None:
    traj = trial.trajectory
    stale = mocap.stale() if mocap is not None else []
    if stale:
        say(f"  warning: no recent pose from {stale}")
    if isinstance(traj, T.Motion):
        log = recorder.run_motion(arm, sessions, traj, cfg["poll_hz"], mocap, stop, on_sample)
        saved, joints = sessions, list(traj.joints)
    else:
        log = recorder.run(arm, sessions[traj.joint], traj, cfg["poll_hz"], mocap, stop, on_sample)
        saved, joints = sessions[traj.joint], [traj.joint]
    recorder.save(session_dir / trial.name, trial, log, saved, arm, {"mocap_stale_at_start": stale, "dry_run": dry_run})
    rtt = np.median(log.enc_rtt_ns) / 1e6 if log.enc_rtt_ns else math.nan
    say(f"  {trial.name:42s} {len(log.cmd_t_ns):5d} cmd  {len(log.enc_t_ns):6d} enc at "
        f"{recorder.read_rate(log, joints):5.0f} Hz a joint  rtt {rtt:4.1f} ms  missed {log.missed_reads}  "
        f"skipped {log.skipped}" + ("" if log.mocap is None else f"  mocap {len(log.mocap['t_ns'])}"))


def cmd_plan(args, cfg: dict) -> None:
    sessions = sessions_for()
    trials = pick(trials_for(args.joint, args.hold, sessions, cfg), args.only)
    print("The dashboard's settings, which every move keeps:\n" + caps_line(sessions))
    print(f"Checking {len(trials)} trials in sim, from the preset ...")
    checked = safety.route(trials, {}, safety.Checker(sessions, moving=moving_for(args.joint)))
    print("\n".join(route_lines(checked, sessions)))


def record(args, cfg: dict, trials: list[T.Trial]) -> None:
    session_dir = Path(args.session)
    todo = [t for t in trials if not recorder.done(session_dir / t.name)]
    print(f"{len(todo)} of {len(trials)} trials to record into {session_dir}")
    if not todo:
        return
    preset = {j: 0.0 for j in safety.ARM_JOINTS}
    with robot.connect(args.channel, args.interface, dry_run=args.dry_run, start_deg=preset) as arm:
        sessions = sessions_for(arm)
        print("The dashboard's settings, which every move keeps:\n" + caps_line(sessions))
        read = arm.read_positions(list(safety.ARM_JOINTS), timeout=0.3)
        missing = [j for j in safety.ARM_JOINTS if j not in read]
        if missing:
            raise SystemExit(f"no encoder reading from {missing}: nothing moved")
        start = {j: read[j].deg for j in safety.ARM_JOINTS}
        print("The arm stands at " + ", ".join(f"{j} {d:.1f}" for j, d in start.items()))
        print("Checking the route in sim, from there ...")
        checked = safety.route(todo, start, safety.Checker(sessions, moving=moving_for(getattr(args, "joint", ""))))
        print("\n".join(route_lines(checked, sessions)))
        if checked.problems:
            raise SystemExit("nothing moved")
        recorder.new_session(session_dir, args.people.split(",") if args.people else [], arm, args.dry_run)
        mocap = None
        if not args.no_mocap and not args.dry_run:
            from simgap.mocap.logger import MocapLogger

            mocap = MocapLogger().__enter__()
            recorder.add_to_session(session_dir, "mocap", mocap.info())
        try:
            if not args.dry_run and not args.yes and input("Type go to start moving the arm: ").strip() != "go":
                print("nothing moved")
                return
            execute(arm, sessions, checked, session_dir, cfg, mocap, dry_run=args.dry_run)
        finally:
            if mocap is not None:
                mocap.__exit__(None, None, None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help="list a joint's route and check it in sim; nothing connects")
    p.add_argument("--joint", choices=CHOICES, required=True)
    p.add_argument("--hold", help="only this hold's trials (e.g. loaded)")
    p.add_argument("--only", help="only trials whose name contains this (e.g. sin10, steps-s0, sweep)")
    for name, text in (("run", "record a joint's trials"), ("sync", "record the sync move"),
                       ("rest", "record the noise floor")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--session", required=True, help="the session's folder, data/YYYY-MM-DD_<tag>")
        if name == "run":
            p.add_argument("--joint", choices=CHOICES, required=True)
            p.add_argument("--hold", help="only this hold's trials (e.g. loaded)")
            p.add_argument("--only", help="only trials whose name contains this (e.g. sin10, steps-s0, sweep)")
        p.add_argument("--dry-run", action="store_true", help="simulated boards; print the motion frames")
        p.add_argument("--channel", help="the CAN adapter: slcan's serial port (found if omitted), or can0")
        p.add_argument("--interface", default="slcan", choices=("slcan", "socketcan"))
        p.add_argument("--people", help="comma-separated, for session.json")
        p.add_argument("--no-mocap", action="store_true", help="record without OptiTrack")
        p.add_argument("--yes", action="store_true", help="do not ask before moving")
    args = parser.parse_args()
    cfg = T.load()
    if args.command == "plan":
        cmd_plan(args, cfg)
        return
    if args.command == "run":
        trials = pick(trials_for(args.joint, args.hold, sessions_for(), cfg), args.only)
    else:
        trials = session_trials(args.command, cfg, Path(args.session))
    record(args, cfg, trials)


if __name__ == "__main__":
    main()
