"""The real-arm session software, against robotic_arm's simulated boards on an in-process bus: no hardware, no network.

simgap.robot (caps, safe box, e-stop), simgap.record (E1's plan, the recorder, its files) and simgap.mocap (the MQTT
pose recorder, fed messages directly).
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


# ---- caps and the safe box -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("joint", "accel", "acc"), [
    ("base_yaw", 200.0, 156), ("shoulder_pitch", 200.0, 227), ("elbow_pitch", 200.0, 229),
    ("forearm_roll", 200.0, 122), ("wrist_pitch", 200.0, 122), ("wrist_roll", 235.3, 1)])
def test_mks_acc_matches_the_sims_table(joint, accel, acc):
    """docs/sim.md's table: the ramp each joint's 0xF5 carries, rounded down so the cap is never exceeded."""
    assert robot.mks_acc(accel, robot.joint_config(joint).gear_ratio) == acc


def test_a_joint_without_a_safe_box_cannot_move():
    limits = robot.load_limits()
    del limits["safe_box"]["elbow_pitch"]
    with pytest.raises(KeyError, match="safe_box"):
        robot.session("elbow_pitch", limits=limits)


def test_session_holds_the_speed_to_the_arms_saved_limit():
    with robot.connect(dry_run=True) as arm:
        s = robot.session("base_yaw", arm)
        saved = arm.joints["base_yaw"].limits().max_speed_dps
    cap = robot.load_limits()["joint"]["max_speed_deg_s"]
    assert s.speed_dps == min(cap, saved)
    assert s.capped_by_arm == (saved < cap)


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
    """[3]'s sinusoid and the held-out start angle are test; the axis sweep is neither."""
    _, trials = plans
    for ts in trials.values():
        for t in ts:
            name, split = t.trajectory.name, t.trajectory.split
            if name == "sin20-2.5" or name == "steps-s2":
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


def test_the_test_sinusoid_is_3s():
    traj = T.sine("base_yaw", 0.0, 20.0, 2.5, 20.0, 50.0, 1.0, "test")
    assert traj.extent() == pytest.approx((-20.0, 20.0), abs=0.01)   # 50 Hz samples miss the exact peak
    assert len(traj.times_s) == 20 * 50 + 1 and traj.duration_s == 22.0


def test_a_target_outside_the_box_refuses_the_plan():
    t = T.Trial("x", T.steps("base_yaw", 160.0, [20.0], 1.0, 0.5, "train", "steps-s0"), "default", {}, 1)
    with pytest.raises(ValueError, match="outside the safe box"):
        T.check([t], (-170.0, 170.0))


def test_e1_poses_are_inside_the_urdf_and_holdable(plans):
    """Every pose the plan visits, mapped to the URDF by the Twin's map, is one the sim can follow and the arm holds."""
    pytest.importorskip("mujoco")
    from simgap.record.e1 import check_in_sim

    _, trials = plans
    for ts in trials.values():
        firsts = {t.trajectory.name.split("_")[0]: t for t in ts if t.rep == 1}   # one of each trajectory
        assert check_in_sim(list(firsts.values()), samples=5) == []


def test_the_sim_check_catches_the_preset_pose():
    """The shoulder's preset (arm 0 deg) is URDF -134.41, past the URDF's -120: the sim cannot replay it."""
    pytest.importorskip("mujoco")
    from simgap.record.e1 import check_in_sim

    t = T.Trial("bad", T.rest("base_yaw", 1.0), "default", {"shoulder_pitch": 0.0, "elbow_pitch": 0.0}, 1)
    t = T.Trial("bad", T.sync("base_yaw", 0.0, 10.0, 1.0, 0.5), "default", t.hold, 1)
    assert check_in_sim([t])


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


def test_an_error_mid_trial_sends_the_emergency_stop():
    with pytest.raises(RuntimeError, match="boom"), robot.connect(dry_run=True) as arm:
        fake = arm.fake
        arm.move_joints({"base_yaw": 5.0}, speed_dps=20.0, acc=156)
        raise RuntimeError("boom")
    for joint_id in fake.boards:
        assert any(f[0] == Cmd.EMERGENCY_STOP for f in fake.sent_to(joint_id)), joint_id


def test_frames_to_one_board_stay_a_millisecond_apart():
    with robot.connect(dry_run=True) as arm:
        for _ in range(20):
            arm.read_positions(["base_yaw"], timeout=0.05)
        times = [f.timestamp for f in arm.fake.received if f.can_id == arm.joints["base_yaw"].config.can_id]
    assert np.diff(times).min() >= robot.TX_GAP_S * 0.9


def test_new_session_records_the_configs_and_the_map(tmp_path):
    with robot.connect(dry_run=True) as arm:
        s = recorder.new_session(tmp_path / "2026-12-06_test", ["a", "b"], arm, dry_run=True)
    assert s["arm_settings"]["joints"]["shoulder_pitch"]["urdf_offset_deg"] == pytest.approx(-134.41)
    assert "[safe_box]" in s["limits_toml"] and "[sine_test]" in s["e1_toml"]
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
