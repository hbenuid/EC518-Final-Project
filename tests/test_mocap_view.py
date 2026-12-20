"""The OptiTrack viewer's registration and joint angles, on synthetic Motive poses (no network, no window)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

pytest.importorskip("mujoco")

from simgap.mocap import register as R
from simgap.mocap import view as V

HELD = {"forearm_roll": 0.3, "wrist_pitch": -0.5, "wrist_roll": 0.2}
# The arm's own degrees -> URDF, as session.json's copy of arm_settings.json gives it: (offset, direction).
URDF_MAP = {"base_yaw": (0.0, 1.0), "shoulder_pitch": (-134.41, -1.0), "elbow_pitch": (89.41, -1.0),
            "forearm_roll": (0.0, 1.0), "wrist_pitch": (-17.14, 1.0), "wrist_roll": (0.0, 1.0)}


def rotation(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def transform(axis, angle: float, pos) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation(axis, angle), pos
    return T


# Each body's place on its link (T_body<-link), and the arm's base in Motive's frame (Y up, so the base is turned).
A_TRUE = {"base": transform([1, 2, 3], 0.7, [0.05, -0.02, 0.1]),
          "upper_arm": transform([-1, 0.5, 0.2], 2.1, [0.12, 0.03, -0.01]),
          "forearm": transform([0.3, -1, 1], 1.2, [-0.02, 0.04, 0.09]),
          "tip": transform([1, 1, -0.4], 0.4, [0.01, -0.03, 0.05])}
WORLD = transform([1, 0, 0], -math.pi / 2, [1.5, 0.8, -0.4]) @ transform([0, 0, 1], 0.6, [0, 0, 0])


@pytest.fixture(scope="module")
def fk():
    return R.ArmFK()


def bodies_at(fk, q: dict[str, float], base_moved: np.ndarray | None = None) -> dict[str, np.ndarray]:
    f = fk(q)
    world = WORLD if base_moved is None else WORLD @ base_moved
    return {b: world @ f[link] @ R.inv(A_TRUE[b]) for b, link in R.BODIES.items()}


def sweeps() -> list[dict[str, float]]:
    """The E1 axis sweeps, as joint angles (URDF rad): base_yaw with the shoulder still, then the shoulder."""
    out = [dict(base_yaw=y, shoulder_pitch=0.9, elbow_pitch=1.2, **HELD) for y in np.linspace(-0.8, 0.8, 25)]
    return out + [dict(base_yaw=0.0, shoulder_pitch=s, elbow_pitch=1.2, **HELD) for s in np.linspace(0.3, 1.4, 25)]


def assert_registered(reg: R.Registration, mm: float = 0.01, deg: float = 0.01) -> None:
    for body, A in A_TRUE.items():
        error = R.inv(A) @ reg.A[body]
        assert R.angle_deg(error[:3, :3]) < deg, body
        assert np.linalg.norm(error[:3, 3]) * 1e3 < mm, body


def test_the_registration_finds_each_body_on_its_link(fk):
    reg = R.solve([R.Sample(bodies_at(fk, q), q) for q in sweeps()], fk)
    assert_registered(reg)
    assert reg.held == pytest.approx(HELD)
    assert all(f["rot_max_deg"] < 1e-3 and f["pos_max_mm"] < 1e-3 for f in reg.fit.values())


def test_the_registration_refuses_when_the_shoulder_did_not_move(fk):
    still = [q for q in sweeps() if q["shoulder_pitch"] == 0.9]
    with pytest.raises(ValueError, match="shoulder_pitch moved only"):
        R.solve([R.Sample(bodies_at(fk, q), q) for q in still], fk)


def test_joint_angles_come_back_from_the_tracked_links(fk):
    reg = R.solve([R.Sample(bodies_at(fk, q), q) for q in sweeps()], fk)
    q = dict(base_yaw=0.4, shoulder_pitch=1.0, elbow_pitch=0.7, **HELD)
    seen = bodies_at(fk, q)
    base = seen["base"] @ reg.A["base"]
    links = {R.BODIES[b]: R.inv(base) @ seen[b] @ reg.A[b] for b in seen}
    got, off = R.joint_angles(links, fk, dict(base_yaw=0.3, shoulder_pitch=0.9, elbow_pitch=0.6, **HELD))
    assert [got[j] for j in R.ARM_JOINTS] == pytest.approx([q[j] for j in R.ARM_JOINTS], abs=1e-6)
    assert max(off.values()) < 1e-4


def test_the_tracker_shows_no_gap_when_optitrack_agrees_and_sees_the_base_move(fk):
    reg = R.solve([R.Sample(bodies_at(fk, q), q) for q in sweeps()], fk)
    tracker = V.Tracker(reg, fk)
    q = dict(base_yaw=0.2, shoulder_pitch=0.8, elbow_pitch=1.0, **HELD)
    v = tracker.step(bodies_at(fk, q), q)
    assert v is not None
    assert set(v.gaps) == set(V.GAP_LINKS) and all(mm < 1e-3 and deg < 1e-3 for mm, deg in v.gaps.values())
    # 1e-3 as for the gaps: an angle from arccos near the identity has a rounding floor near 1e-6 deg, which Linux's
    # BLAS crosses (1.7e-6 deg in CI) where macOS's does not.
    assert v.drift == pytest.approx((0.0, 0.0), abs=1e-3) and not v.missing
    # The base slides 2 mm and the forearm's body is hidden: the drift shows, the forearm is drawn from the angles.
    seen = bodies_at(fk, q, base_moved=transform([0, 0, 1], 0.0, [0.002, 0, 0]))
    del seen["forearm"]
    v = tracker.step(seen, q)
    assert v is not None
    assert v.drift[0] == pytest.approx(2.0, abs=1e-6) and v.missing == ["forearm"]
    assert "forearm_link" not in v.tracked and "forearm_link" in v.links


def test_text_reads_in_the_arm_s_own_degrees(fk):
    reg = R.solve([R.Sample(bodies_at(fk, q), q) for q in sweeps()], fk)
    q = dict(base_yaw=0.2, shoulder_pitch=-0.8, elbow_pitch=1.0, **HELD)   # the arm's -88.6, inside its range
    v = V.Tracker(reg, fk).step(bodies_at(fk, q), q)
    assert v is not None
    left, right = V.text(v, URDF_MAP, "test")
    row = left.split("\n").index("shoulder_pitch")
    encoder = float(right.split("\n")[row].split()[0])
    assert encoder == pytest.approx((math.degrees(-0.8) + 134.41) / -1.0, abs=0.01)
    assert V.arm_deg("elbow_pitch", math.radians(89.41 - 20.0), URDF_MAP) == pytest.approx(20.0)


def test_the_scene_has_a_mocap_body_per_link_and_the_balls(fk):
    from robotic_arm.kinematics import load_markers

    model = V.build_scene()
    assert {model.body(i).name for i in range(model.nbody)} >= {f"mc/{link}" for link in V.LINKS}
    balls = [model.geom(i).name for i in range(model.ngeom) if model.geom(i).name.startswith("ball/")]
    assert len(balls) == len(load_markers()) > 0


# ---- a recorded session, in the recorder's own files ------------------------------------------------------------------


def quat_xyzw(R3: np.ndarray) -> list[float]:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R3.flatten())
    return [q[1], q[2], q[3], q[0]]


def write_sweep(session_dir, fk, joint: str, values_deg: np.ndarray, hold_deg: dict[str, float]) -> None:
    """One sweep trial as simgap.record.recorder writes it: meta.json, enc.npz (counts), mocap.npz (poses)."""
    trial = session_dir / f"e1_{joint}_sweep_r1"
    trial.mkdir(parents=True)
    joint_map = {"can_id": 1, "gear_ratio": 1 / 6, "sign": -1, "zero_deg": 2.5}
    counts_per_deg = 16384 / 360.0 / joint_map["gear_ratio"]
    t_ns = (1_000_000_000 + np.arange(len(values_deg)) * 10_000_000).astype(np.int64)
    counts = np.round((values_deg - joint_map["zero_deg"]) * joint_map["sign"] * counts_per_deg).astype(np.int64)
    np.savez(trial / "enc.npz", t_ns=t_ns, rtt_ns=np.zeros_like(t_ns), joint=np.array([joint] * len(t_ns)),
             counts=counts)
    rows = {"t_ns": [], "body": [], "pos": [], "quat": []}
    for k, deg in enumerate(values_deg):
        arm = {j: 0.0 for j in R.ARM_JOINTS} | hold_deg | {joint: float(deg)}
        q = {j: math.radians(URDF_MAP[j][0] + URDF_MAP[j][1] * arm[j]) for j in R.ARM_JOINTS}
        for b, T in bodies_at(fk, q).items():
            rows["t_ns"].append(t_ns[k] + 2_000_000)
            rows["body"].append(b)
            rows["pos"].append(T[:3, 3])
            rows["quat"].append(quat_xyzw(T[:3, :3]))
    np.savez(trial / "mocap.npz", t_ns=np.array(rows["t_ns"], np.int64), body=np.array(rows["body"]),
             pos=np.array(rows["pos"]), quat=np.array(rows["quat"]))
    meta = {"joint": joint, "joint_map": joint_map, "hold": {"name": "default", "pose_deg": hold_deg},
            "trajectory": {"name": "sweep", "kind": "sweep"}}
    (trial / "meta.json").write_text(json.dumps(meta))


def test_register_from_a_recorded_session_and_replay_it(tmp_path, fk):
    session_dir = tmp_path / "2026-12-07_test"
    session_dir.mkdir()
    settings = {"joints": {j: {"urdf_offset_deg": o, "urdf_direction": d} for j, (o, d) in URDF_MAP.items()}}
    (session_dir / "session.json").write_text(json.dumps({"arm_settings": settings, "robotic_arm_commit": "x"}))
    # E1's sweeps go there and back, so the poses' 2 ms of lag behind the encoder pulls both ways and cancels.
    def there_and_back(lo, hi):
        return np.concatenate([np.linspace(lo, hi, 120), np.linspace(hi, lo, 120)])

    write_sweep(session_dir, fk, "base_yaw", there_and_back(-40, 40), {"shoulder_pitch": -80.0, "elbow_pitch": 10.0})
    write_sweep(session_dir, fk, "shoulder_pitch", there_and_back(-120, -40), {"base_yaw": 0.0, "elbow_pitch": 10.0})
    out = tmp_path / "registration.json"
    V.main(["register", "--session", str(session_dir), "--out", str(out)])
    reg = R.Registration.load(out)
    # Encoder counts round to 0.0037 deg at base_yaw, and the lag cancels only on average: close, not exact.
    assert_registered(reg, mm=0.5, deg=0.02)
    assert reg.source["trials"] == ["e1_base_yaw_sweep_r1", "e1_shoulder_pitch_sweep_r1"]
    frames = list(V.replay_frames(session_dir, "e1_shoulder_pitch_sweep_r1", speed=100.0, loop=False))
    assert frames and set(frames[0][1]) == set(R.BODIES)


def test_register_from_still_poses_typed_off_the_dashboard(fk):
    """The preset, base_yaw at +30 and -30, the shoulder at -20: the angles typed in arm degrees, as snap keeps them."""
    poses = [{}, {"base_yaw": 30.0}, {"base_yaw": -30.0}, {"shoulder_pitch": -20.0}, {"shoulder_pitch": -35.0}]
    snaps = []
    for named in poses:
        arm = {j: 0.0 for j in R.ARM_JOINTS} | named
        q = {j: math.radians(URDF_MAP[j][0] + URDF_MAP[j][1] * arm[j]) for j in R.ARM_JOINTS}
        snaps.append({"arm_deg": arm, "bodies": {b: {"T": T.tolist()} for b, T in bodies_at(fk, q).items()}})
    reg = R.solve(V.snapshot_samples(snaps, URDF_MAP), fk)
    assert_registered(reg, mm=0.01, deg=0.01)
    assert reg.start["shoulder_pitch"] == pytest.approx(math.radians(-134.41))
    assert V.parse_angles("base_yaw=31.2, elbow_pitch=-5")["base_yaw"] == 31.2


def test_the_dashboard_s_angles_feed_the_ghost(fk):
    """A datagram in the dashboard's share format (v1) reaches the tracker; unhomed and simulated ones do not."""
    import socket
    import time

    angles = V.DashboardAngles(port=0)
    try:
        def send(msg: dict) -> None:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.sendto(json.dumps(msg).encode(), ("127.0.0.1", angles.port))
            time.sleep(0.1)

        reading = {"deg": 10.0, "urdf_deg": 10.0, "t_ns": time.time_ns(), "homed": True, "referenced": True,
                   "online": True}
        send({"v": 1, "t_ns": time.time_ns(), "simulated": True, "joints": {"base_yaw": reading}})
        assert angles.latest() == ({}, {})
        send({"v": 1, "t_ns": time.time_ns(), "simulated": False,
              "joints": {"base_yaw": reading, "elbow_pitch": reading | {"homed": False, "referenced": False}}})
        q, deg = angles.latest()
        assert q == {"base_yaw": pytest.approx(math.radians(10.0))} and deg == {"base_yaw": 10.0}
    finally:
        angles.close()
    reg = R.solve([R.Sample(bodies_at(fk, s), s) for s in sweeps()], fk)
    true = dict(base_yaw=0.2, shoulder_pitch=0.8, elbow_pitch=1.0, **HELD)
    v = V.Tracker(reg, fk).step(bodies_at(fk, true), {"base_yaw": 0.2})
    assert v is not None
    assert v.gaps and all(mm < 1e-3 for mm, _ in v.gaps.values())
    left, right = V.text(v, URDF_MAP, "x")
    assert right.split("\n")[left.split("\n").index("elbow_pitch")].split()[0] == "-"


def test_arm_degrees_wrap_where_a_map_passes_half_a_turn():
    """wrist_roll's map puts the arm's 0 at URDF 178.9 deg; a reading just past it must not come out near -360."""
    urdf_map = {"wrist_roll": (178.9, 1.0)}
    assert V.arm_deg("wrist_roll", math.radians(-179.0), urdf_map) == pytest.approx(2.1)
    assert V.arm_deg("wrist_roll", math.radians(170.0), urdf_map) == pytest.approx(-8.9)
    assert V.wrap_deg(180.0) == 180.0 and V.wrap_deg(-180.0) == 180.0 and V.wrap_deg(190.0) == pytest.approx(-170.0)


def test_disagreements_name_the_joints_the_encoders_got_wrong():
    """Before a run the window checks the encoders against OptiTrack: a board whose count restarted reads its home
    angle wherever the joint stands (Dec 7). Only the joints between two tracked links are checked."""
    import math

    from simgap.mocap import view as V

    links = ("base_link", "upper_arm_link", "forearm_link", "wrist_roll_link")
    q_mocap = {j: 0.0 for j in V.R.ARM_JOINTS}
    urdf_map = {j: (0.0, 1.0) for j in V.R.ARM_JOINTS}
    enc = {j: 0.0 for j in V.R.ARM_JOINTS} | {"wrist_pitch": -85.0, "base_yaw": 5.0}
    v = V.View(links={}, tracked=set(links), q_mocap=q_mocap, q_enc=None, off_axis_deg={})
    problems, unchecked = V.disagreements(v, enc, urdf_map)
    assert len(problems) == 1 and problems[0].startswith("wrist_pitch") and unchecked == []
    v = V.View(links={}, tracked=set(links) - {"upper_arm_link"}, q_mocap=q_mocap, q_enc=None, off_axis_deg={})
    _, unchecked = V.disagreements(v, enc | {"wrist_pitch": 0.0}, urdf_map)
    assert set(unchecked) == {"base_yaw", "shoulder_pitch", "elbow_pitch", "forearm_roll"}
    assert math.isclose(V.AGREE_DEG, 15.0)


def test_disagreements_leave_out_a_slipping_drive():
    """wrist_roll's drive slips (Lab 1), so OptiTrack's gripper wanders from its encoder: Dec 9, 64 deg after three
    runs. The check before a run leaves it out, naming it as not checked, and still checks the other joints."""
    from simgap.mocap import view as V

    links = ("base_link", "upper_arm_link", "forearm_link", "wrist_roll_link")
    q_mocap = {j: 0.0 for j in V.R.ARM_JOINTS}
    urdf_map = {j: (0.0, 1.0) for j in V.R.ARM_JOINTS}
    enc = {j: 0.0 for j in V.R.ARM_JOINTS} | {"wrist_roll": -63.9}
    v = V.View(links={}, tracked=set(links), q_mocap=q_mocap, q_enc=None, off_axis_deg={})
    problems, _ = V.disagreements(v, enc, urdf_map)
    assert len(problems) == 1 and problems[0].startswith("wrist_roll")
    assert V.SLIPPING == ("wrist_roll",)
    problems, unchecked = V.disagreements(v, enc, urdf_map, skip=V.SLIPPING)
    assert problems == [] and unchecked == ["wrist_roll"]
    problems, _ = V.disagreements(v, enc | {"elbow_pitch": 40.0}, urdf_map, skip=V.SLIPPING)
    assert len(problems) == 1 and problems[0].startswith("elbow_pitch")
