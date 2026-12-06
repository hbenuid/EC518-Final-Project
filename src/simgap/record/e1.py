"""E1 on the real arm: plan, check and record the single-joint trials of configs/e1.toml (docs/experiments.md).

    uv run python -m simgap.record.e1 plan --joint base_yaw                  # the trials, their time, checked in sim
    uv run python -m simgap.record.e1 run --session data/2026-12-06_e1 --joint base_yaw --dry-run
    uv run python -m simgap.record.e1 rest --session data/2026-12-06_e1     # the noise floor (mocap)
    uv run python -m simgap.record.e1 sync --session data/2026-12-06_e1     # the sync move, at the start and the end
    uv run python -m simgap.record.e1 run --session data/2026-12-06_e1 --joint base_yaw --only sin20
    uv run python -m simgap.record.e1 run --session data/2026-12-06_e1 --joint shoulder_pitch --hold loaded

Before a session (simgap.robot.arm): power on, home every joint in robotic-arm's dashboard, close the dashboard. A
run asks for "go" before anything moves, skips trials already recorded (rerun after a stop to carry on), and on Ctrl+C
or any error sends 0xF7 to every board. --dry-run drives simulated boards and prints the motion frames instead.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from simgap.record import recorder
from simgap.record import trajectories as T
from simgap.robot import arm as robot

DRIVEN = ("base_yaw", "shoulder_pitch", "elbow_pitch")
OVERHEAD_S = 4.0   # bringing the joint to its start and saving, per trial (an estimate)


def trials_for(joint: str, hold: str | None, sessions: dict[str, robot.Session], cfg: dict) -> list[T.Trial]:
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


def check_in_sim(trials: list[T.Trial], samples: int = 9) -> list[str]:
    """Each trial's poses mapped to the URDF by the Twin's map (robotic_arm's saved settings) and checked in the sim:
    inside the URDF's range and holdable (simgap.sim.actuator.holdable), with the wrist at its preset. Returns the
    problems, empty when there are none."""
    import mujoco
    from robotic_arm.settings import load

    from simgap.sim import actuator, scene

    settings = load()
    model = scene.arm("all").compile()
    data = mujoco.MjData(model)
    wrist = {j: math.radians(settings.joints[j].to_urdf(0.0)) for j in ("forearm_roll", "wrist_pitch", "wrist_roll")}
    problems, seen = [], {}
    for trial in trials:
        traj = trial.trajectory
        lo, hi = traj.extent() if traj.start_deg is not None or len(traj.targets_deg) else (0.0, 0.0)
        for deg in np.linspace(lo, hi, samples) if hi >= lo else []:
            pose = trial.hold | {traj.joint: float(deg)}
            key = tuple(round(pose.get(j, 0.0), 1) for j in DRIVEN)
            if key in seen:
                ok = seen[key]
            else:
                q = [math.radians(settings.joints[j].to_urdf(pose.get(j, 0.0))) for j in DRIVEN]
                inside = all(model.joint(j).range[0] - 1e-6 <= q[i] <= model.joint(j).range[1] + 1e-6
                             for i, j in enumerate(DRIVEN))
                data.qpos[:] = 0.0
                for j, v in wrist.items():
                    data.joint(j).qpos[0] = v
                ok = seen[key] = inside and actuator.holdable(model, q, data=data)
            if not ok:
                problems.append(f"{trial.name}: {dict(zip(DRIVEN, key, strict=True))} (arm deg) is outside the URDF's "
                                "range or not holdable")
                break
    return problems


def cmd_plan(args, cfg: dict) -> None:
    sessions = {j: robot.session(j) for j in DRIVEN}
    trials = trials_for(args.joint, args.hold, sessions, cfg)
    s = sessions[args.joint]
    print(f"{args.joint}: {s.speed_dps:g} deg/s, {s.accel_dps2:g} deg/s^2 (MKS acc {s.acc}), safe box {s.box}")
    total = 0.0
    for t in trials:
        total += t.trajectory.duration_s + OVERHEAD_S
        lo, hi = t.trajectory.extent()
        print(f"  {t.name:42s} {t.trajectory.split:7s} {t.trajectory.duration_s:6.1f} s  {lo:7.1f} .. {hi:7.1f} deg"
              f"  hold {t.hold}")
    print(f"{len(trials)} trials, about {total / 60:.0f} min")
    if not args.no_sim_check:
        problems = check_in_sim(trials)
        print("sim check: every pose inside the URDF's range and holdable" if not problems
              else "sim check FAILED:\n  " + "\n  ".join(problems))


def record(args, cfg: dict, trials: list[T.Trial]) -> None:
    session_dir = Path(args.session)
    todo = [t for t in trials if not recorder.done(session_dir / t.name)]
    print(f"{len(todo)} of {len(trials)} trials to record into {session_dir}")
    if not todo:
        return
    if not args.no_sim_check:
        problems = check_in_sim(todo)
        if problems:
            raise SystemExit("sim check failed, nothing moved:\n  " + "\n  ".join(problems))
    start = {j: 0.0 for j in DRIVEN} | todo[0].hold
    with robot.connect(args.channel, args.interface, dry_run=args.dry_run, start_deg=start) as arm:
        sessions = {j: robot.session(j, arm) for j in DRIVEN}
        for j, s in sessions.items():
            if s.capped_by_arm:
                print(f"note: {j} moves at the arm's saved {s.speed_dps:g} deg/s, under the session cap")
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
            hold = None
            for trial in todo:
                if trial.hold != hold:
                    recorder.move_to(arm, sessions, trial.hold)
                    hold = trial.hold
                if trial.trajectory.start_deg is not None:
                    recorder.move_to(arm, sessions, {trial.trajectory.joint: trial.trajectory.start_deg})
                stale = mocap.stale() if mocap is not None else []
                if stale:
                    print(f"  warning: no recent pose from {stale}")
                log = recorder.run(arm, sessions[trial.trajectory.joint], trial.trajectory, cfg["poll_hz"], mocap)
                recorder.save(session_dir / trial.name, trial, log, sessions[trial.trajectory.joint], arm,
                              {"mocap_stale_at_start": stale, "dry_run": args.dry_run})
                n = len(log.enc_t_ns)
                span = (log.enc_t_ns[-1] - log.enc_t_ns[0]) / 1e9 if n > 1 else 0.0
                rtt = np.median(log.enc_rtt_ns) / 1e6 if n else math.nan
                print(f"  {trial.name:42s} {len(log.cmd_t_ns):5d} cmd  {n:6d} enc at {(n - 1) / span if span else 0:5.0f}"
                      f" Hz  rtt {rtt:4.1f} ms  missed {log.missed_reads}  skipped {log.skipped}"
                      + ("" if log.mocap is None else f"  mocap {len(log.mocap['t_ns'])}"))
        finally:
            if mocap is not None:
                mocap.__exit__(None, None, None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="list a joint's trials and check them in sim; nothing connects")
    plan.add_argument("--joint", choices=DRIVEN, required=True)
    plan.add_argument("--hold", help="only this hold's trials (e.g. loaded)")
    plan.add_argument("--no-sim-check", action="store_true")
    for name, text in (("run", "record a joint's trials"), ("sync", "record the sync move"),
                       ("rest", "record the noise floor")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--session", required=True, help="the session's folder, data/YYYY-MM-DD_<tag>")
        if name == "run":
            p.add_argument("--joint", choices=DRIVEN, required=True)
            p.add_argument("--hold", help="only this hold's trials (e.g. loaded)")
            p.add_argument("--only", help="only trials whose name contains this (e.g. sin20, steps-s0, sweep)")
        p.add_argument("--dry-run", action="store_true", help="simulated boards; print the motion frames")
        p.add_argument("--channel", help="the CAN adapter: slcan's serial port (found if omitted), or can0")
        p.add_argument("--interface", default="slcan", choices=("slcan", "socketcan"))
        p.add_argument("--people", help="comma-separated, for session.json")
        p.add_argument("--no-mocap", action="store_true", help="record without OptiTrack")
        p.add_argument("--no-sim-check", action="store_true")
        p.add_argument("--yes", action="store_true", help="do not ask before moving")
    args = parser.parse_args()
    cfg = T.load()
    if args.command == "plan":
        cmd_plan(args, cfg)
        return
    if args.command == "run":
        trials = trials_for(args.joint, args.hold, {j: robot.session(j) for j in DRIVEN}, cfg)
        if args.only:
            trials = [t for t in trials if args.only in t.name]
    else:
        trial = session_trial(args.command, cfg)
        n = 1
        while recorder.done(Path(args.session) / f"{args.command}_r{n}"):
            n += 1
        trials = [T.Trial(f"{args.command}_r{n}", trial.trajectory, trial.hold_name, trial.hold, n)]
    record(args, cfg, trials)


if __name__ == "__main__":
    main()
