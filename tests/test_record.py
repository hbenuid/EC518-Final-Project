"""The real-arm session software, against robotic_arm's simulated boards on an in-process bus: no hardware, no network.

simgap.robot (the dashboard's limits, speed and ramp, e-stop, the adapter guard), simgap.record (E1's plan, the route
and its sim check, the recorder, its files, STOP) and simgap.mocap (the MQTT pose recorder, fed messages directly).
"""

import json
import math

import numpy as np
import pytest

pytest.importorskip("robotic_arm")

from robotic_arm.motor_driver import Cmd

from simgap.mocap.logger import Recorder, parse
from simgap.record import recorder
from simgap.record import trajectories as T
from simgap.robot import arm as robot

DRIVEN = ("base_yaw", "shoulder_pitch", "elbow_pitch")


# ---- the dashboard's limits, speed and ramp ----------------------------------------------------------------------------


@pytest.mark.parametrize(("joint", "accel", "acc"), [
    ("base_yaw", 200.0, 156), ("shoulder_pitch", 200.0, 227), ("elbow_pitch", 200.0, 229),
    ("forearm_roll", 200.0, 122), ("wrist_pitch", 200.0, 122), ("wrist_roll", 235.3, 1)])
def test_mks_acc_matches_the_sims_table(joint, accel, acc):
    """docs/sim.md's table: the ramp each joint's 0xF5 carries, rounded down so the cap is never exceeded."""
    assert robot.mks_acc(accel, robot.joint_config(joint).gear_ratio) == acc


def test_ramp_accel_inverts_mks_acc():
    for joint in DRIVEN:
        gear = robot.joint_config(joint).gear_ratio
        for acc in (1, 100, 229):
            assert robot.mks_acc(robot.ramp_accel(acc, gear), gear) == acc


def test_a_joint_without_saved_limits_cannot_move():
    from robotic_arm.settings import load

    open_ended = load().with_joint("elbow_pitch", min_deg=None)
    with pytest.raises(ValueError, match="no Min and Max"):
        robot.session("elbow_pitch", settings=open_ended)


def test_session_is_the_dashboards_limits_speed_and_ramp():
    """Every move at the saved normal speed (never the faster Speed limit) down to a whole motor RPM, with the saved
    ramp, inside the saved Min / Max (the user's call, Dec 7)."""
    with robot.connect(dry_run=True) as arm:
        for joint in DRIVEN:
            s = robot.session(joint, arm)
            saved = arm.joints[joint].settings
            assert saved is not None
            j = arm.joints[joint]
            rpm = j.dps_to_rpm(s.speed_dps)
            assert rpm == pytest.approx(round(rpm)) and j.check_move(s.box[0], s.speed_dps)[1] == round(rpm)
            assert min(saved.speed_dps, saved.max_speed_dps) - j.rpm_to_dps(1) < s.speed_dps
            assert s.speed_dps <= min(saved.speed_dps, saved.max_speed_dps)
            assert s.acc == saved.acc and s.box == saved.limits_deg()
            assert s.accel_dps2 == pytest.approx(robot.ramp_accel(saved.acc, robot.joint_config(joint).gear_ratio))
            assert s.limits().max_acc == saved.acc   # robotic_arm refuses a steeper ramp


def test_port_holders_names_another_program_with_the_device_open(tmp_path):
    """The guard that keeps the window off the adapter while the dashboard has it: lsof's view of a file another
    process holds open."""
    import shutil
    import subprocess
    import sys

    if shutil.which("lsof") is None:
        pytest.skip("no lsof")
    path = tmp_path / "fake-tty"
    path.write_text("")
    child = subprocess.Popen([sys.executable, "-c", f"f = open({str(path)!r}); import time; time.sleep(30)"])
    try:
        for _ in range(50):
            if robot.port_holders(str(path)):
                break
            import time

            time.sleep(0.1)
        assert any(f"({child.pid})" in h for h in robot.port_holders(str(path)))
    finally:
        child.kill()
    with path.open():
        assert robot.port_holders(str(path)) == []   # this process itself does not count


# ---- E1's plan ---------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def plans():
    sessions = {j: robot.session(j) for j in DRIVEN}
    return sessions, {j: T.plan(j, sessions[j].speed_dps, sessions[j].accel_dps2, sessions[j].box) for j in DRIVEN}


def test_every_trial_stays_in_the_safe_box_with_a_unique_name(plans):
    sessions, trials = plans
    for joint, ts in trials.items():
        T.check(ts, sessions[joint].box)   # raises if not
        assert ts[0].trajectory.kind == "sweep"


def test_the_split_is_the_configs(plans):
    """The test sinusoid and the held-out start angle are test; the axis sweep is neither."""
    _, trials = plans
    te = T.load()["sine_test"]
    test_sine = f"sin{te['amplitude_deg']:g}-{te['period_s']:g}"
    for ts in trials.values():
        for t in ts:
            name, split = t.trajectory.name, t.trajectory.split
            if name == test_sine or name == "steps-s2":
                assert split == "test", t.name
            elif name == "sweep":
                assert split == "session"
            else:
                assert split == "train", t.name


def test_streamed_train_trajectories_stay_under_the_caps(plans):
    sessions, trials = plans
    for joint, ts in trials.items():
        s = sessions[joint]
        for t in ts:
            traj = t.trajectory
            if traj.kind not in ("sine", "chirp") or traj.split == "test":
                continue
            dt = 1.0 / T.load()["rate_hz"]
            q = traj.targets_deg[:-1]
            v, a = np.diff(q) / dt, np.diff(q, 2) / dt**2
            assert np.abs(v).max() <= T.CAP_SHARE * s.speed_dps * 1.02, t.name
            assert np.abs(a).max() <= T.CAP_SHARE * s.accel_dps2 * 1.05, t.name


def test_the_test_sinusoid_is_one_every_joint_can_follow(plans):
    """[3]'s 20 deg / 2.5 s needs 126 deg/s^2, past every DRIVEN joint's dashboard ramp, so the plan refuses it."""
    sessions, _ = plans
    cfg = T.load()
    for joint, s in sessions.items():
        te = cfg["sine_test"]
        assert not T.too_fast(te["amplitude_deg"], te["period_s"], s.speed_dps, s.accel_dps2), joint
        old = cfg | {"sine_test": te | {"amplitude_deg": 20.0, "period_s": 2.5}}
        with pytest.raises(ValueError, match="test sinusoid"):
            T.plan(joint, s.speed_dps, s.accel_dps2, s.box, old)


def test_steps_wait_for_the_move_to_end():
    traj = T.steps("shoulder_pitch", -80.0, [20.0], 1.5, 1.0, "train", "steps-s0", 15.0, 22.4)
    gaps = np.diff(traj.times_s)
    assert gaps[0] == pytest.approx(T.move_time(20.0, 15.0, 22.4) + 1.5)
    assert T.move_time(20.0, 15.0, 22.4) > 1.5   # the old fixed 1.5 s would not have let it arrive


def test_a_target_outside_the_limits_refuses_the_plan():
    t = T.Trial("x", T.steps("base_yaw", 160.0, [20.0], 1.0, 0.5, "train", "steps-s0", 15.0, 78.4), "default", {}, 1)
    with pytest.raises(ValueError, match="outside the limits"):
        T.check([t], (-170.0, 170.0))


# ---- the route, checked in sim -----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def checker(plans):
    pytest.importorskip("mujoco")
    from simgap.record import safety

    return safety.Checker(plans[0])


@pytest.mark.parametrize("joint", DRIVEN)   # one test per joint, so parallel runs spread them
def test_e1_routes_pass_the_check(plans, checker, joint):
    """One of each trajectory of each joint, from the preset and back: limits, URDF range, load, the table and the
    arm itself, with 10 deg of slack."""
    from simgap.record import safety

    _, trials = plans
    firsts = list({t.trajectory.name: t for t in trials[joint] if t.rep == 1}.values())
    checked = safety.route(firsts, {}, checker)
    assert checked.problems == []
    assert all(r.floor_m >= 0.05 and r.gap_m >= 0.01 for r in checked.closest.values())


def test_the_route_refuses_a_trial_the_sim_cannot_replay(checker):
    """The shoulder's preset (arm 0 deg) is URDF -134.41, past the URDF's -120: a trial there is refused."""
    from simgap.record import safety

    t = T.Trial("bad", T.sync("base_yaw", 0.0, 10.0, 1.0, 0.5), "default", {"shoulder_pitch": 0.0, "elbow_pitch": 0.0}, 1)
    assert any("URDF" in p for p in safety.route([t], {}, checker).problems)


def test_the_route_refuses_a_pose_on_the_table(checker):
    """Inside the dashboard's limits the arm can still reach the table: the shoulder pitched forward to its Max with
    the elbow out puts the wrist below the table top and the elbow into the base. The route starts there, so the check
    measures that pose alone, not every pose on the way to it (a minute of contact checks)."""
    from simgap.record import safety

    hold = {"shoulder_pitch": 14.0, "elbow_pitch": 87.0}
    t = T.Trial("table", T.rest("base_yaw", 1.0), "default", hold, 1)
    problems = safety.route([t], hold, checker).problems
    assert any(p.startswith("table:") and "above the table" in p for p in problems)


def test_the_route_moves_one_joint_at_a_time_and_comes_back(checker):
    """Each step starts where the one before left the arm, and the last move brings it back to where it started."""
    from simgap.record import safety

    t = T.Trial("s", T.sync("base_yaw", 0.0, 10.0, 1.0, 0.5), "default", {"shoulder_pitch": -80.0, "elbow_pitch": 10.0},
                1)
    checked = safety.route([t], {}, checker)
    pose = {j: 0.0 for j in safety.ARM_JOINTS}
    for step in checked.steps:
        assert step.pose == pose
        if isinstance(step, safety.Move):
            pose = pose | {step.joint: step.to_deg}
    assert pose == {j: 0.0 for j in safety.ARM_JOINTS}
    assert sum(isinstance(step, safety.Move) for step in checked.steps) == 4   # out and back, two joints each way


def test_a_joint_already_there_within_rounding_is_not_moved(checker):
    """An encoder reading -0.0003 deg where the trial starts at 0 is there: no move, and the trial is not refused."""
    from simgap.record import safety

    t = T.Trial("s", T.sync("base_yaw", 0.0, 10.0, 1.0, 0.5), "default", {"shoulder_pitch": -80.0, "elbow_pitch": 10.0},
                1)
    checked = safety.route([t], {"base_yaw": -0.0003}, checker)
    assert checked.problems == []
    assert not any(isinstance(s, safety.Move) and s.joint == "base_yaw" for s in checked.steps[:3])


def test_a_region_with_a_bad_corner_is_refused(checker):
    good, _, _ = checker.region({"shoulder_pitch": (-85.0, -75.0), "elbow_pitch": (5.0, 15.0)}, {}, slack_deg=5.0)
    assert good == []
    bad, reading, _ = checker.region({"shoulder_pitch": (5.0, 14.0), "elbow_pitch": (80.0, 87.0)}, {}, slack_deg=0.0)
    assert bad and reading.floor_m < 0.05


# ---- the all-joints set ------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def all_trials(plans):
    sessions, _ = plans
    return T.plan_all({j: s.speed_dps for j, s in sessions.items()}, {j: s.accel_dps2 for j, s in sessions.items()},
                      {j: s.box for j, s in sessions.items()})


def test_all_joints_moves_stay_in_their_box_and_under_the_caps(plans, all_trials):
    sessions, _ = plans
    cfg = T.load()
    names = set()
    for t in all_trials:
        m = t.trajectory
        names.add(t.name)
        assert isinstance(m, T.Motion) and m.joints == DRIVEN
        assert (m.targets_deg[-1] == [m.start[j] for j in m.joints]).all()   # ends where it started
        assert t.trajectory.split == ("test" if m.params["seed"] in cfg["all"]["test_seeds"] else "train")
        if m.kind == "wander":
            dt = 1.0 / cfg["rate_hz"]
            q = m.targets_deg[:-1]
            for k, j in enumerate(m.joints):
                assert np.abs(np.diff(q[:, k])).max() / dt <= T.CAP_SHARE * sessions[j].speed_dps * 1.02, t.name
                assert np.abs(np.diff(q[:, k], 2)).max() / dt**2 <= T.CAP_SHARE * sessions[j].accel_dps2 * 1.05
    assert len(names) == len(all_trials)


def test_hops_hold_until_the_slowest_joint_arrives(plans):
    sessions, _ = plans
    speed = {j: s.speed_dps for j, s in sessions.items()}
    accel = {j: s.accel_dps2 for j, s in sessions.items()}
    box = {"base_yaw": (-10.0, 10.0), "shoulder_pitch": (-90.0, -70.0), "elbow_pitch": (0.0, 20.0)}
    m = T.hops(3, box, 4, speed, accel, 1.5, 1.0, "train")
    at = np.array([m.start[j] for j in m.joints])
    for i in range(len(m.times_s) - 1):
        slowest = max(T.move_time(m.targets_deg[i, k] - at[k], speed[j], accel[j]) for k, j in enumerate(m.joints))
        assert m.times_s[i + 1] - m.times_s[i] == pytest.approx(slowest + 1.5)
        at = m.targets_deg[i]


# ---- the recorder, on simulated boards ---------------------------------------------------------------------------------


def short_steps(start: float) -> T.Trajectory:
    return T.Trajectory("steps-test", "step", "train", "base_yaw", start, np.array([0.2, 0.9]),
                        np.array([start + 5.0, start]), 1.6)


def test_a_trial_streams_targets_polls_the_encoder_and_writes_data_md_files(tmp_path):
    with robot.connect(dry_run=True, start_deg={"base_yaw": 10.0}) as arm:
        s = robot.session("base_yaw", arm)
        recorder.move_to(arm, {"base_yaw": s}, {"base_yaw": 10.0})
        traj = short_steps(10.0)
        log = recorder.run(arm, s, traj, poll_hz=100.0)
        trial = T.Trial("e1_base_yaw_steps-test_r1", traj, "default", {}, 1)
        recorder.save(tmp_path / trial.name, trial, log, s, arm)
        joint = arm.joints["base_yaw"]
        target_counts = joint.deg_to_counts(15.0)
    d = tmp_path / trial.name
    assert recorder.done(d) and not (tmp_path / (trial.name + ".partial")).exists()
    cmd, enc = np.load(d / "cmd.npz"), np.load(d / "enc.npz")
    assert list(cmd["target_counts"]) == [target_counts, joint.deg_to_counts(10.0)]
    assert cmd["accepted"].all() and (cmd["acc"] == s.acc).all()
    assert np.all(np.diff(enc["t_ns"]) > 0) and np.all(enc["rtt_ns"] >= 0)
    assert len(enc["t_ns"]) > 50
    # The joint got to the step's target and came back.
    assert np.abs(enc["counts"] - target_counts).min() < abs(target_counts - joint.deg_to_counts(10.0)) * 0.05
    meta = json.loads((d / "meta.json").read_text())
    assert meta["split"] == "train" and meta["recorded"]["commands"] == 2 and meta["joint"] == "base_yaw"


def test_a_motion_records_every_joint_in_one_trial(tmp_path):
    """The all-joints set: each command row and each encoder row names its joint, and every joint is read."""
    box = {"base_yaw": (-5.0, 5.0), "shoulder_pitch": (-85.0, -75.0), "elbow_pitch": (5.0, 15.0)}
    start = {j: (lo + hi) / 2 for j, (lo, hi) in box.items()}
    with robot.connect(dry_run=True, start_deg=start) as arm:
        sessions = {j: robot.session(j, arm) for j in DRIVEN}
        speed = {j: s.speed_dps for j, s in sessions.items()}
        accel = {j: s.accel_dps2 for j, s in sessions.items()}
        m = T.hops(1, box, 2, speed, accel, 0.2, 0.2, "train")
        log = recorder.run_motion(arm, sessions, m, poll_hz=100.0)
        trial = T.Trial("e1_all_hops-s1_r1", m, "all", {}, 1)
        recorder.save(tmp_path / trial.name, trial, log, sessions, arm)
    cmd, enc = np.load(tmp_path / trial.name / "cmd.npz"), np.load(tmp_path / trial.name / "enc.npz")
    assert sorted(set(cmd["joint"])) == sorted(DRIVEN) and len(cmd["t_ns"]) == 3 * len(m.times_s)
    assert set(DRIVEN) <= set(enc["joint"]) and cmd["accepted"].all()
    held = [j for j in set(enc["joint"]) if j not in DRIVEN]
    assert held and all((enc["joint"] == j).sum() == 2 for j in held)   # the wrist: read before and after only
    meta = json.loads((tmp_path / trial.name / "meta.json").read_text())
    assert meta["joint"] == "all" and meta["joints"] == list(DRIVEN) and set(meta["session_caps"]) == set(DRIVEN)


def test_stop_mid_trial_raises_and_sends_the_emergency_stop():
    """The window's STOP: the run raises Stopped within a poll, and connect() sends 0xF7 to every board."""
    import threading

    stop = threading.Event()
    traj = T.Trajectory("long", "step", "train", "base_yaw", 0.0, np.array([0.1]), np.array([5.0]), 30.0)
    with pytest.raises(recorder.Stopped), robot.connect(dry_run=True) as arm:
        fake = arm.fake
        s = robot.session("base_yaw", arm)
        threading.Timer(0.3, stop.set).start()
        recorder.run(arm, s, traj, poll_hz=100.0, stop=stop)
    assert fake is not None
    for joint_id in fake.boards:
        assert any(f[0] == Cmd.EMERGENCY_STOP for f in fake.sent_to(joint_id)), joint_id


def test_an_error_mid_trial_sends_the_emergency_stop():
    with pytest.raises(RuntimeError, match="boom"), robot.connect(dry_run=True) as arm:
        fake = arm.fake
        arm.move_joints({"base_yaw": 5.0}, speed_dps=20.0, acc=156)
        raise RuntimeError("boom")
    assert fake is not None
    for joint_id in fake.boards:
        assert any(f[0] == Cmd.EMERGENCY_STOP for f in fake.sent_to(joint_id)), joint_id


def test_frames_to_one_board_stay_a_millisecond_apart():
    with robot.connect(dry_run=True) as arm:
        fake = arm.fake
        assert fake is not None
        for _ in range(20):
            arm.read_positions(["base_yaw"], timeout=0.05)
        times = [f.timestamp for f in fake.received if f.can_id == arm.joints["base_yaw"].config.can_id]
    assert np.diff(times).min() >= robot.TX_GAP_S * 0.9


def test_new_session_records_the_configs_and_the_map(tmp_path):
    with robot.connect(dry_run=True) as arm:
        s = recorder.new_session(tmp_path / "2026-12-06_test", ["a", "b"], arm, dry_run=True)
    assert s["arm_settings"]["joints"]["shoulder_pitch"]["urdf_offset_deg"] == pytest.approx(-134.41)
    assert "speed_dps" in s["arm_settings"]["joints"]["elbow_pitch"]   # the speeds and ramps the run kept
    assert "[sine_test]" in s["e1_toml"] and "[all]" in s["e1_toml"]
    assert json.loads((tmp_path / "2026-12-06_test" / "session.json").read_text())["people"] == ["a", "b"]


# ---- the mocap recorder ------------------------------------------------------------------------------------------------


def pose(x: float, stamp: float = 1.5) -> bytes:
    return json.dumps({"pos": [x, 0.2, 0.3], "rot": [0.0, 0.0, 0.0, 1.0],
                       "metadata": {"motive_timestamp": stamp, "frame": 7}}).encode()


def test_mocap_keeps_only_what_arrives_between_begin_and_end():
    clock = iter(range(100, 1000, 10))
    rec = Recorder({"base": "rb/arm_base", "tip": "rb/arm_tip"}, clock=lambda: next(clock))
    rec.on_message("rb/arm_base", pose(0.0))          # before begin: counted, not kept
    rec.begin()
    rec.on_message("rb/arm_base", pose(0.1, 2.0))
    rec.on_message("rb/someone_else", pose(9.0))      # not ours
    rec.on_message("rb/arm_tip", b"not json")
    rec.on_message("rb/arm_tip", pose(0.2, 2.1))
    rows = rec.end()
    rec.on_message("rb/arm_tip", pose(0.3))           # after end
    assert list(rows["body"]) == ["base", "tip"]
    assert list(rows["t_ns"]) == [110, 140]
    assert rows["pos"][:, 0] == pytest.approx([0.1, 0.2])
    assert rows["quat"].shape == (2, 4) and rows["motive_timestamp"] == pytest.approx([2.0, 2.1])
    assert json.loads(rows["payload"][0])["metadata"]["frame"] == 7   # the raw payload is kept whole
    assert rec.bad == 1 and rec.seen == {"base": 2, "tip": 2}


def test_mocap_parse_rejects_what_is_not_a_pose():
    assert parse(pose(1.0))[0] == [1.0, 0.2, 0.3]
    assert math.isnan(parse(json.dumps({"pos": [0, 0, 0], "rot": [0, 0, 0, 1]}))[2])
    for bad in (b"{}", b'{"pos": [1, 2], "rot": [0, 0, 0, 1]}', b"[]"):
        with pytest.raises(ValueError):
            parse(bad)


def test_a_dry_run_passes_the_homing_check_on_its_own_record(monkeypatch, tmp_path):
    """connect() checks the homing before anything moves (robotic_arm's Arm.check_homing); a dry run's simulated
    boards are homed in a temporary record, so the user's record is never read or written."""
    from robotic_arm import homing
    from robotic_arm.arm import HomingError
    from robotic_arm.motor_driver import Cmd as C

    users = tmp_path / "users-homing.json"
    monkeypatch.setattr(homing, "default_path", lambda fake=False: users)
    with robot.connect(dry_run=True, start_deg={"base_yaw": 12.0}) as arm:
        assert arm.homed and arm.homing_path != users
        assert arm.read_positions(["base_yaw"])["base_yaw"].deg == pytest.approx(12.0, abs=0.01)
        with pytest.raises(HomingError, match="is the user's"):
            arm.send_all(bytes([C.GO_HOME]))
    assert not users.exists()


# ---- the recording window's video ------------------------------------------------------------------------------------


def test_trial_video_keeps_real_time_and_takes_its_name_when_saved(tmp_path):
    """The window's video of a trial: frames at FPS a second of wall clock (a late frame is repeated), written as
    <trial>.partial.mp4 and renamed <trial>.mp4 once the trial's data is saved."""
    import time

    pytest.importorskip("tkinter")
    pytest.importorskip("imageio_ffmpeg")
    import imageio.v2 as imageio

    from simgap.record.app import FPS, TrialVideo, compose

    partial = tmp_path / "videos" / "e1_x_r1.partial.mp4"
    video = TrialVideo(partial)
    frame = compose(np.zeros((520, 720, 3), np.uint8), "0:08.03 / 0:14.00", "e1_x_r1\nblue = encoders, orange = OptiTrack")
    start = time.monotonic()
    while time.monotonic() - start < 1.0:
        video.offer(frame)
        time.sleep(0.1)   # slower than FPS: the frames in between are repeats
    path = video.close(tmp_path / "videos" / "e1_x_r1.mp4")
    assert path.name == "e1_x_r1.mp4" and path.exists() and not partial.exists()
    assert abs(imageio.get_reader(path).count_frames() - FPS) <= 4   # ty: ignore[missing-attribute]  # the ffmpeg reader's own


def test_the_video_leaves_the_view_uncovered_and_the_run_clock_reads_hundredths():
    """The text and the run's time go on a panel beside the view, never over the arm (the user's call, Dec 8), and the
    run's time reads to 0.01 s."""
    pytest.importorskip("tkinter")
    from simgap.record.app import PANEL_W, _clock, compose

    view = np.full((520, 720, 3), 90, np.uint8)
    frame = compose(view, "0:08.03 / 0:14.00", "e2_pose_dr_test-01_r1\n" + "\n".join(["x" * 70] * 30))
    assert frame.shape == (520, 720 + PANEL_W, 3)
    assert np.array_equal(frame[:, :720], view)
    assert (frame[:, 720:] != frame[0, -1]).any()   # something is written on the panel
    assert _clock(8.034) == "0:08.03" and _clock(59.999) == "1:00.00" and _clock(-0.004) == "0:00.00"


# ---- replaying a recording in sim --------------------------------------------------------------------------------------


def test_a_recorded_run_replays_in_sim_from_its_files_alone(tmp_path):
    """Record a short route on simulated boards, then rebuild it in sim from session.json and the recorded files only
    (the user's requirement, Dec 7): every joint, the held ones too, follows its record within the sim's own lag. The
    run starts at the preset, the shoulder past the URDF's range, and holds the shoulder at -20, just inside it: a
    short move each way (at -80 the moves took 13 s)."""
    pytest.importorskip("mujoco")
    from simgap.record import e1, replay, safety

    session_dir = tmp_path / "2026-12-07_replay"
    cfg = T.load()
    trial = T.Trial("e1_base_yaw_steps-test_r1", T.steps("base_yaw", 0.0, [5.0], 0.3, 0.3, "train", "steps-test", 15.0,
                                                         78.4), "default", {"shoulder_pitch": -20.0}, 1)
    with robot.connect(dry_run=True, start_deg={j: 0.0 for j in safety.ARM_JOINTS}) as arm:
        sessions = e1.sessions_for(arm)
        checked = safety.route([trial], {}, safety.Checker(sessions))
        assert checked.problems == []
        recorder.new_session(session_dir, [], arm, dry_run=True)
        e1.execute(arm, sessions, checked, session_dir, cfg | {"poll_hz": 100.0}, say=lambda _t: None, dry_run=True)
    enc = np.load(session_dir / trial.name / "enc.npz")
    assert set(enc["joint"]) == set(safety.ARM_JOINTS)    # the held joints are on record
    for name in ("trial", "run"):
        rec = (replay.load_trial(session_dir, trial.name) if name == "trial"
               else replay.load_run(session_dir, next((session_dir / "runs").iterdir()).name))
        r = replay.replay(rec)
        rms = r.rms()
        assert set(rms) == set(safety.ARM_JOINTS), name
        assert max(rms.values()) < 0.5, (name, rms)


# ---- the every-joint set and the gripper's clearance ---------------------------------------------------------------


def test_the_gripper_by_the_forearm_is_measured_on_the_surfaces():
    """Hulls put the gripper 1.1 mm from the forearm at wrist_pitch +35; their surfaces, measured on 2 mm lattices
    and read short by the most the lattices can miss, keep 11-14 mm (Dec 7). The check takes the larger of the two,
    so a reading is never closer than the hulls say."""
    pytest.importorskip("mujoco")
    import mujoco
    from robotic_arm.settings import load

    from simgap.sim.clearance import Clearance

    settings = load()
    joints = ("base_yaw", "shoulder_pitch", "elbow_pitch", "forearm_roll", "wrist_pitch", "wrist_roll")
    c = Clearance(moving=joints, slack_deg=0.0)
    i, j = (c.link.index(n) for n in ("forearm_link", "wrist_roll_link"))
    for wp in (-60.0, 0.0, 35.0):
        pose = {"shoulder_pitch": -80.0, "elbow_pitch": 10.0, "wrist_pitch": wp}
        c.measure({k: math.radians(settings.joint(k).to_urdf(pose.get(k, 0.0))) for k in joints})
        hull = mujoco.mj_geomDistance(c.model, c.data, i, j, 0.1, None)
        reading = max(hull, c.surface_gap(i, j))   # what the check takes: never closer than the hulls
        assert 0.010 < reading < 0.016, (wp, hull, reading)
        if wp == 35.0:
            assert hull < 0.003   # the hulls alone would have called it a collision


def test_six_joint_hops_record_and_replay_on_simulated_boards(tmp_path, monkeypatch):
    """The every-joint set's path end to end, small: a route through six-joint hops, checked, recorded on simulated
    boards (every joint's commands and readings), and replayed in sim from the files. The arm starts where the hops
    do, and the box is checked on its corners and a few random poses: the moves from the preset and a full check took
    a minute (test_a_recorded_run_replays_in_sim_from_its_files_alone records moves from the preset)."""
    pytest.importorskip("mujoco")
    from simgap.record import e1, replay, safety

    monkeypatch.setattr(safety, "REGION_SAMPLES", 20)
    session_dir = tmp_path / "2026-12-07_every"
    box = {"base_yaw": (-5.0, 5.0), "shoulder_pitch": (-85.0, -75.0), "elbow_pitch": (5.0, 15.0),
           "forearm_roll": (-10.0, 10.0), "wrist_pitch": (-20.0, -10.0), "wrist_roll": (-10.0, 10.0)}
    caps = e1.sessions_for()
    m = T.hops(1, box, 2, {j: s.speed_dps for j, s in caps.items()}, {j: s.accel_dps2 for j, s in caps.items()}, 0.2,
               0.2, "train")
    start = {j: 0.0 for j in safety.ARM_JOINTS} | m.start
    with robot.connect(dry_run=True, start_deg=start) as arm:
        sessions = e1.sessions_for(arm)
        trial = T.Trial("e1_every_hops-s1_r1", m, "every", {}, 1)
        checked = safety.route([trial], start, safety.Checker(sessions, moving=safety.ARM_JOINTS))
        assert checked.problems == []
        recorder.new_session(session_dir, [], arm, dry_run=True)
        e1.execute(arm, sessions, checked, session_dir, T.load() | {"poll_hz": 100.0}, say=lambda _t: None,
                   dry_run=True)
    cmd = np.load(session_dir / trial.name / "cmd.npz")
    assert set(cmd["joint"]) == set(safety.ARM_JOINTS) and cmd["accepted"].all()
    rms = replay.replay(replay.load_trial(session_dir, trial.name)).rms()
    assert set(rms) == set(safety.ARM_JOINTS) and max(rms.values()) < 0.5, rms


def test_every_joint_kinds_and_splits():
    sessions = {j: robot.session(j) for j in ("base_yaw", "shoulder_pitch", "elbow_pitch", "forearm_roll",
                                               "wrist_pitch", "wrist_roll")}
    from simgap.record import e1

    cfg = T.load()
    both = e1.trials_for("every", None, sessions, cfg)
    hops = e1.trials_for("every-hops", None, sessions, cfg)
    wander = e1.trials_for("every-wander", None, sessions, cfg)
    assert {t.trajectory.kind for t in hops} == {"hops"} and {t.trajectory.kind for t in wander} == {"wander"}
    assert sorted(t.name for t in both) == sorted(t.name for t in hops + wander)
    assert all(t.name.startswith("e1_every_") and isinstance(t.trajectory, T.Motion)
               and len(t.trajectory.joints) == 6 for t in both)
    assert {t.trajectory.split for t in both if t.trajectory.params["seed"] in cfg["every"]["test_seeds"]} == {"test"}


# ---- stopping on its own: a silent board, and the live guard --------------------------------------------------------


def test_a_board_that_goes_silent_mid_trial_stops_the_run():
    """Dec 7 the shoulder's ground wire fell out and the run went on 11 s on its last reading: now a polled board that
    answers nothing for SILENT_S raises BoardSilent, and connect() sends 0xF7 to every board."""
    import threading
    import time

    traj = T.Trajectory("long", "step", "train", "base_yaw", 0.0, np.array([0.1]), np.array([5.0]), 30.0)
    with pytest.raises(recorder.BoardSilent, match="base_yaw"), robot.connect(dry_run=True) as arm:
        fake, base = arm.fake, arm.joints["base_yaw"].config.can_id
        assert fake is not None and base is not None
        board = fake.boards[base]
        threading.Timer(0.3, lambda: setattr(board, "respond", False)).start()
        start = time.monotonic()
        try:
            recorder.run(arm, robot.session("base_yaw", arm), traj, poll_hz=100.0)
        finally:
            caught = time.monotonic() - start
    assert caught < 0.3 + recorder.SILENT_S + 0.3   # silent from 0.3 s: caught SILENT_S later, not 30 s later
    assert fake is not None
    others = [i for i in fake.boards if i != base]
    assert all(any(f[0] == Cmd.EMERGENCY_STOP for f in fake.sent_to(i)) for i in others)


def _bodies_for(q: dict[str, float], reg) -> dict[str, np.ndarray]:
    """Motive's body poses for the arm at URDF angles q, through registration reg: each link's frame from the arm's
    kinematics, times the inverse of its body's place on it (the base body put so the base sits at the origin)."""
    from simgap.mocap import register as R

    f = R.ArmFK()(q)
    return {body: f[link] @ np.linalg.inv(reg.A[body]) for body, link in R.BODIES.items()}


@pytest.fixture(scope="module")
def guard_setup():
    pytest.importorskip("mujoco")
    from robotic_arm.settings import load

    from simgap.mocap import register as R
    from simgap.mocap import view as V
    from simgap.record import guard as G

    path = sorted(V.RUNS.glob("*/registration.json"), key=lambda p: p.stat().st_mtime)
    if not path:
        pytest.skip("no OptiTrack registration in runs/mocap")
    settings = load()
    reg = R.Registration.load(path[-1])
    return G, settings, reg, path[-1], V.settings_map()


def test_the_live_guard_lets_a_planned_pose_pass_and_stops_on_drift_or_the_table(guard_setup):
    G, settings, reg, path, umap = guard_setup
    joints = ("base_yaw", "shoulder_pitch", "elbow_pitch", "forearm_roll", "wrist_pitch", "wrist_roll")

    def urdf(deg):
        return {j: np.radians(settings.joint(j).to_urdf(deg.get(j, 0.0))) for j in joints}

    upright = {"shoulder_pitch": -80.0, "elbow_pitch": 10.0}
    enc = {j: upright.get(j, 0.0) for j in joints}
    guard = G.LiveGuard(path, settings, umap)
    assert guard.check(_bodies_for(urdf(upright), reg), enc) is None
    # The upper arm falls 40 deg while the shoulder's encoder holds (the Dec 7 fall).
    guard = G.LiveGuard(path, settings, umap)
    reason = guard.check(_bodies_for(urdf(upright | {"shoulder_pitch": -120.0}), reg), enc)
    assert reason and "shoulder_pitch" in reason
    # The arm OptiTrack sees reaches the table, the encoders agreeing: the clearance trips.
    low = {"shoulder_pitch": 14.0, "elbow_pitch": 87.0}
    guard = G.LiveGuard(path, settings, umap)
    reason = guard.check(_bodies_for(urdf(low), reg), {j: low.get(j, 0.0) for j in joints})
    assert reason and "table" in reason
    # No base body in a frame: passed over, not a stop.
    assert G.LiveGuard(path, settings, umap).check({}, enc) is None


def test_the_windows_watch_stops_the_run_when_the_guard_trips(guard_setup):
    """The window's watch loop: quiet while OptiTrack agrees, and once the upper arm falls it records why and sets
    the run's stop (which makes the recorder raise Stopped and connect() send 0xF7)."""
    import threading
    import time
    import types

    pytest.importorskip("tkinter")
    from simgap.record.app import App

    G, settings, reg, path, umap = guard_setup
    joints = ("base_yaw", "shoulder_pitch", "elbow_pitch", "forearm_roll", "wrist_pitch", "wrist_roll")
    upright = {"shoulder_pitch": -80.0, "elbow_pitch": 10.0}
    enc = {j: upright.get(j, 0.0) for j in joints}

    def stream(deg):
        bodies = _bodies_for({j: np.radians(settings.joint(j).to_urdf(deg.get(j, 0.0))) for j in joints}, reg)
        return {b: (time.time_ns(), T_[:3, 3], _quat(T_)) for b, T_ in bodies.items()}

    feed = {"now": stream(upright)}
    window = types.SimpleNamespace(logger=types.SimpleNamespace(latest=lambda: {b: (time.time_ns(), p, q) for b, (_, p, q)
                                                                                 in feed["now"].items()}),
                                   stop=threading.Event(), live_enc=enc, guard_reason=None)
    watching = threading.Event()
    watching.set()
    posted = []
    thread = threading.Thread(target=App._watch, args=(window, G.LiveGuard(path, settings, umap), watching,
                                                       posted.append))
    thread.start()
    time.sleep(1.0)
    assert not window.stop.is_set()
    feed["now"] = stream(upright | {"shoulder_pitch": -120.0})
    thread.join(timeout=5.0)
    assert window.stop.is_set() and "shoulder_pitch" in window.guard_reason
    assert posted and "LIVE GUARD" in posted[-1][1]


def _quat(T: np.ndarray) -> list[float]:
    """A 4x4's rotation as (x, y, z, w), as Motive streams it."""
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, T[:3, :3].flatten())
    return [q[1], q[2], q[3], q[0]]


def test_sessions_go_to_the_main_checkouts_data_folder():
    """Run from a git worktree or the main checkout, the windows default to the main checkout's data/, so every
    recording lands in one place."""
    root = recorder.data_root()
    assert root.name == "data"
    assert (root.parent / ".git").is_dir() or not (recorder.REPO / ".git").exists()
    session = recorder.todays_session("e2")
    assert session.parent == root and session.name.endswith("_e2")


def test_the_windows_never_pick_a_registration_labelled_old(tmp_path, monkeypatch):
    """runs/mocap/*_old predate the arm's current balls (the user's call, Dec 8): until a new one is made, none."""
    import os

    from simgap.mocap import view as V
    from simgap.record import app

    monkeypatch.setattr(V, "RUNS", tmp_path)
    (tmp_path / "2026-12-07_natnet5_old").mkdir()
    (tmp_path / "2026-12-07_natnet5_old" / "registration.json").write_text("{}")
    assert app.newest_registration() is None
    (tmp_path / "2026-12-08_natnet").mkdir()
    (tmp_path / "2026-12-08_natnet" / "registration.json").write_text("{}")
    os.utime(tmp_path / "2026-12-07_natnet5_old" / "registration.json", (2e9, 2e9))   # the old one, newer on disk
    assert app.newest_registration() == tmp_path / "2026-12-08_natnet" / "registration.json"
