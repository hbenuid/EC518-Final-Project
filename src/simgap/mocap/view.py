"""Where OptiTrack puts the arm: a live or replayed 3D view, beside the arm the encoders describe (docs/mocap.md).

    uv run python -m simgap.mocap.view register --session data/2026-12-08_e1     # once, from its E1 axis sweeps
    uv run mjpython -m simgap.mocap.view live --registration runs/mocap/2026-12-08_natnet/registration.json
    uv run mjpython -m simgap.mocap.view replay --session data/2026-12-07_e1_old --trial e1_base_yaw_sweep_r1

On macOS the window needs `mjpython` (MuJoCo's launcher); `register` does not.

- Orange links are where OptiTrack tracks them: the base, upper arm, forearm and gripper, each from its Motive body
  through the registration. The links between them (turret, elbow block, wrist) are drawn from the joint angles read
  off the tracked links, in a paler tone. Small spheres are the balls at their spots in robotic-arm's markers.json.
- The blue ghost is the arm at its encoder angles. Replay: the trial's encoder, the hold pose and the preset. Live:
  the angles robotic-arm's dashboard sends one way over UDP (127.0.0.1:8766, its PR #220), for the joints it shows
  and counts from your homing; a joint it doesn't give stands where OptiTrack puts it.
- The text gives each joint's angle from the encoder and from OptiTrack (the arm's own degrees, as the dashboard shows
  them), each tracked pair's off-axis residual, each tracked link's gap from the ghost, and how far the base has moved.

The registration holds while Motive's body definitions do: re-register after a body is re-made in Motive.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from simgap.mocap import register as R

REPO = Path(__file__).resolve().parents[3]
RUNS = REPO / "runs" / "mocap"
LINKS = ("base_link", "shoulder_link", "upper_arm_link", "elbow_link", "forearm_link", "wrist_pitch_link",
         "wrist_roll_link", "jaw_a_link", "jaw_b_link")
TRACKED_LINKS = {link: body for body, link in R.BODIES.items()}
GAP_LINKS = {"upper_arm_link": "upper arm", "forearm_link": "forearm", "wrist_roll_link": "gripper"}
STALE_S = 0.3        # a body not seen for this long is not drawn from its pose
FPS = 30.0
CAMERA = ((0.0, 0.0, 0.22), 1.0, 140.0, -18.0)   # lookat (m), distance (m), azimuth, elevation (deg)

ORANGE, PALE, GHOST, BALL = (0.95, 0.5, 0.1, 1.0), (0.93, 0.8, 0.62, 1.0), (0.45, 0.6, 0.9, 0.3), (0.9, 0.9, 0.9, 1)
SIM = (0.2, 0.75, 0.35, 0.35)   # the policy loop's sim preview


@dataclass
class View:
    """One frame, worked out: every link's pose in the display frame (base_link where the base was first seen)."""

    links: dict[str, np.ndarray]
    tracked: set[str]
    q_mocap: dict[str, float]                       # URDF rad
    q_enc: dict[str, float] | None                  # URDF rad, the joints the encoders gave (possibly not all)
    off_axis_deg: dict[str, float]
    gaps: dict[str, tuple[float, float]] = field(default_factory=dict)   # link -> (mm, deg), OptiTrack vs encoders
    drift: tuple[float, float] = (0.0, 0.0)         # the base since the first frame: mm, deg
    missing: list[str] = field(default_factory=list)


class Tracker:
    """Turns Motive's body poses (and the encoder angles, when there are any) into a View."""

    def __init__(self, reg: R.Registration, fk: R.ArmFK):
        self.reg, self.fk = reg, fk
        self.anchor: np.ndarray | None = None     # T_world<-base_link at the first frame with the base
        self.base: np.ndarray | None = None
        self.q = {j: 0.0 for j in R.ARM_JOINTS} | reg.start | reg.held
        self.seeded = False
        self.searched = False   # the first frame searches widely for each chain's angles; later ones track
        f0 = fk({})
        self.far = {"upper_arm_link": (R.inv(f0["upper_arm_link"]) @ f0["elbow_link"])[:3, 3],
                    "forearm_link": (R.inv(f0["forearm_link"]) @ f0["wrist_pitch_link"])[:3, 3],
                    fk.tool0[0]: fk.tool0[1]}

    def step(self, bodies: dict[str, np.ndarray], q_enc: dict[str, float] | None = None) -> View | None:
        A = self.reg.A
        if "base" in bodies:
            self.base = bodies["base"] @ A["base"]
            if self.anchor is None:
                self.anchor = self.base
        if self.anchor is None:
            return None
        to_display = R.inv(self.anchor)
        measured = {"base_link": to_display @ self.base}
        for body in ("upper_arm", "forearm", "tip"):
            if body in bodies and body in A:
                measured[R.BODIES[body]] = to_display @ bodies[body] @ A[body]
        q_enc = q_enc or None
        if q_enc is not None and not self.seeded:
            self.q |= q_enc
            self.seeded = True
        guess = self.q | ({j: q_enc[j] for j in R.HELD if j in q_enc} if q_enc else {})
        self.q, off = R.joint_angles(measured, self.fk, guess, search=not self.searched)
        self.searched = True
        f = self.fk(self.q)
        links = {}
        for link in LINKS:
            if link in measured:
                links[link] = measured[link]
            else:
                parent = self.fk.parent[link]
                links[link] = links[parent] @ R.inv(f[parent]) @ f[link]
        gaps = {}
        if q_enc is not None:
            fe = self.fk(self.q | q_enc)   # a joint the encoders did not give stands where OptiTrack puts it
            for link, p in self.far.items():
                if link in measured:
                    enc = links["base_link"] @ fe[link]
                    mm = float(np.linalg.norm((links[link] @ [*p, 1.0])[:3] - (enc @ [*p, 1.0])[:3]) * 1e3)
                    gaps[link] = (mm, R.angle_deg(enc[:3, :3].T @ links[link][:3, :3]))
        moved = to_display @ self.base
        drift = (float(np.linalg.norm(moved[:3, 3]) * 1e3), R.angle_deg(moved[:3, :3]))
        missing = [b for b in R.BODIES if b not in bodies]
        return View(links, set(measured), dict(self.q), q_enc, off, gaps, drift, missing)

    def ghost(self, v: View) -> dict[str, float]:
        """The ghost arm's joints: the encoders' where they gave one, OptiTrack's otherwise."""
        return v.q_mocap | (v.q_enc or {})


# ---- the text beside the view ----------------------------------------------------------------------------------------


def wrap_deg(deg: float) -> float:
    """An angle in (-180, 180]."""
    return -((-deg + 180.0) % 360.0 - 180.0)


def arm_deg(joint: str, rad: float, urdf_map: dict[str, tuple[float, float]]) -> float:
    """A URDF angle as the arm's own degrees (the dashboard's), through the saved map (offset, direction), in
    (-180, 180]: wrist_roll's map (robotic-arm #221, offset 178.9) puts its URDF angle past +-180."""
    offset, direction = urdf_map.get(joint, (0.0, 1.0))
    return wrap_deg((math.degrees(rad) - offset) / direction)


def text(v: View, urdf_map: dict[str, tuple[float, float]], head: str) -> tuple[str, str]:
    left, right = [head, "", "arm deg"], ["", "", "encoder   OptiTrack   diff"]
    for j in R.ARM_JOINTS:
        mo = arm_deg(j, v.q_mocap[j], urdf_map)
        if v.q_enc is None or j not in v.q_enc:
            right.append(f"     -     {mo:9.2f}")
        else:
            en = arm_deg(j, v.q_enc[j], urdf_map)
            right.append(f"{en:8.2f}  {mo:9.2f}  {wrap_deg(mo - en):+6.2f}")
        left.append(j + ("" if j in R.DRIVEN else " (held)"))
    left += ["", "off-axis"]
    right += ["", ""]
    for parent, child, joints in R.CHAINS:
        left.append(f"  {parent.removesuffix('_link')} > {child.removesuffix('_link')}")
        right.append(f"{v.off_axis_deg[joints[0]]:.2f} deg" if joints[0] in v.off_axis_deg else "not tracked")
    if v.q_enc is not None:
        left += ["", "gap from the ghost"]
        right += ["", "(far end)"]
        for link, name in GAP_LINKS.items():
            left.append(f"  {name}")
            right.append(f"{v.gaps[link][0]:.1f} mm  {v.gaps[link][1]:.2f} deg" if link in v.gaps else "not tracked")
    left += ["", "base moved"]
    right += ["", f"{v.drift[0]:.2f} mm  {v.drift[1]:.3f} deg"]
    if v.missing:
        left.append("not seen")
        right.append(", ".join(v.missing))
    return "\n".join(left), "\n".join(right)


AGREE_DEG = 15.0   # the most a joint may differ, encoder vs OptiTrack, before a run: Dec 6 measured up to 7.7 (elbow)
# Joints whose drive slips, so OptiTrack sees the link, not the motor: wrist_roll's gripper stopped rolling in Lab 1
# (Dec 8) and was left so (docs/project-log.md P8). The check before a run leaves them out (our call, Dec 9: 64 deg apart
# after three runs); a power cut still shows on the other joints, whose boards lose their counts with it.
SLIPPING = ("wrist_roll",)


def disagreements(v: View, enc_deg: dict[str, float], urdf_map: dict[str, tuple[float, float]],
                  limit_deg: float = AGREE_DEG, skip: tuple[str, ...] = ()) -> tuple[list[str], list[str]]:
    """Where the encoders and OptiTrack disagree by more than `limit_deg`, joint by joint, for the joints OptiTrack
    pins down: the two joints between each pair of tracked links (R.CHAINS). Returns (problems, joints not checked);
    the joints in `skip` are never checked.

    A board whose coordinate restarted (its power went off and back on) reads its home angle wherever the joint
    stands: Dec 7, at the preset, the encoders read the elbow, forearm_roll and wrist_pitch at their home angles,
    40-85 deg from where OptiTrack saw them, and the homing check still passed."""
    problems, unchecked = [], []
    for parent, child, joints in R.CHAINS:
        tracked = parent in v.tracked and child in v.tracked
        for j in joints:
            if not tracked or j not in enc_deg or j in skip:
                unchecked.append(j)
                continue
            mocap = arm_deg(j, v.q_mocap[j], urdf_map)
            diff = wrap_deg(mocap - enc_deg[j])
            if abs(diff) > limit_deg:
                problems.append(f"{j}: encoder {enc_deg[j]:.1f}, OptiTrack {mocap:.1f} ({diff:+.1f} deg)")
    return problems, unchecked


# ---- the scene -------------------------------------------------------------------------------------------------------


def build_scene(markers: bool = True, preview: bool = False):
    """The ghost arm (prefix `enc/`, articulated) and a mocap body per link (`mc/<link>`) carrying that link's meshes,
    plus the balls of robotic-arm's markers.json on their links. With `preview`, also a second articulated arm
    (prefix `sim/`, SIM green), the sim preview of the policy loop (simgap.record.window), and its pose target
    (a mocap body `target`, with the pose reach's orientation bars)."""
    import mujoco

    from simgap.sim import constants as C
    from simgap.sim import scene

    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    spec.option.timestep = C.TIMESTEP   # as the arm's own spec, so attaching it raises no option conflict
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.05], rgba=[0.9, 0.9, 0.92, 1],
                            contype=0, conaffinity=0)
    spec.worldbody.add_light(name="key", pos=[1, -1, 2], dir=[-0.45, 0.45, -0.77],
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.6, 0.6, 0.6], castshadow=False)
    spec.attach(scene.arm("all"), prefix="enc/", frame=spec.worldbody.add_frame())
    bodies = {}
    for geom in list(spec.geoms):
        parent = geom.parent.name
        if not parent.startswith("enc/") or geom.type != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        geom.rgba = GHOST
        link = parent.removeprefix("enc/")
        if link not in bodies:
            bodies[link] = spec.worldbody.add_body(name=f"mc/{link}", mocap=True)
        bodies[link].add_geom(name=f"mc/{link}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=geom.meshname,
                              pos=geom.pos, quat=geom.quat, rgba=ORANGE if link in TRACKED_LINKS else PALE,
                              contype=0, conaffinity=0)
    if markers:
        from robotic_arm.kinematics import load_markers

        for m in load_markers():
            if m.link in bodies:
                bodies[m.link].add_geom(name=f"ball/{m.name}", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                        size=[m.diameter / 2, 0, 0], pos=list(m.centre()), rgba=BALL,
                                        contype=0, conaffinity=0)
    if preview:
        from simgap.sim import tasks

        spec.attach(scene.arm("all"), prefix="sim/", frame=spec.worldbody.add_frame())
        for geom in spec.geoms:
            if geom.parent.name.startswith("sim/") and geom.type == mujoco.mjtGeom.mjGEOM_MESH:
                geom.rgba = SIM
        target = spec.worldbody.add_body(name="target", mocap=True, pos=[0.2, 0.0, 0.3])
        target.add_geom(name="target", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.012, 0, 0],
                        rgba=[0.95, 0.45, 0.1, 0.6], contype=0, conaffinity=0)
        tasks.add_target_axes(target)
    return spec.compile()


def put(model, data, v: View) -> None:
    """Write a View into the scene's data (then run mj_kinematics)."""
    import mujoco

    quat = np.zeros(4)
    for link, T in v.links.items():
        mid = int(model.body(f"mc/{link}").mocapid[0])
        data.mocap_pos[mid] = T[:3, 3]
        mujoco.mju_mat2Quat(quat, T[:3, :3].flatten())
        data.mocap_quat[mid] = quat
    if v.q_enc is not None:
        for j, value in (v.q_mocap | v.q_enc).items():
            data.qpos[model.joint(f"enc/{j}").qposadr[0]] = value


def show(frames: Iterator[tuple[float, dict, dict | None]], tracker: Tracker, urdf_map: dict, title: str,
         status=None) -> None:
    import mujoco
    import mujoco.viewer

    model = build_scene()
    data = mujoco.MjData(model)
    ghost = [i for i in range(model.ngeom) if model.body(int(model.geom_bodyid[i])).name.startswith("enc/")]
    try:
        handle = mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
    except RuntimeError as e:
        raise SystemExit(f"{e}\non macOS, run the viewer with `uv run mjpython -m simgap.mocap.view ...`") from e
    with handle as viewer:
        viewer.cam.lookat[:] = CAMERA[0]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = CAMERA[1:]
        has_ghost = None
        for t, bodies, q_enc in frames:
            if not viewer.is_running():
                break
            v = tracker.step(bodies, q_enc)
            if v is None:
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  f"{title}\nwaiting for the base body", ""))
                viewer.sync()
                continue
            with viewer.lock():
                if has_ghost != bool(q_enc):
                    has_ghost = bool(q_enc)
                    model.geom_rgba[ghost, 3] = GHOST[3] if has_ghost else 0.0
                put(model, data, v)
                mujoco.mj_kinematics(model, data)
            left, right = text(v, urdf_map, f"{title}   t {t:7.2f} s" + (f"\n{status()}" if status else ""))
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right))
            viewer.sync()


# ---- frame sources ---------------------------------------------------------------------------------------------------


ANGLES_PORT = 8766   # robotic-arm's dashboard sends its angles here (--angles-port; dashboard/share.py, format v1)
ANGLES_VERSION = 1


class DashboardAngles:
    """The joint angles robotic-arm's dashboard sends one way over UDP to 127.0.0.1 (PR #220, share.py): 20 JSON
    datagrams a second, each joint's dashboard angle, URDF angle (the dashboard's own map), the encoder reading's
    time.time_ns(), and whether it is homed or referenced. Nothing goes back; the dashboard's safety is untouched.
    Only one program can listen on the port."""

    def __init__(self, port: int = ANGLES_PORT, accept_simulated: bool = False):
        import socket
        import threading

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind(("127.0.0.1", port))
        except OSError as e:
            raise SystemExit(f"cannot listen for the dashboard's angles on 127.0.0.1:{port} ({e}): another program "
                             "holds the port") from e
        self.sock.settimeout(0.2)
        self.port = self.sock.getsockname()[1]
        self.accept_simulated = accept_simulated
        self.joints: dict[str, dict] = {}
        self.received_ns = 0
        self.wrong_version: int | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                data = self.sock.recv(65536)
            except TimeoutError:
                continue
            except OSError:
                return
            try:
                msg = json.loads(data)
            except ValueError:
                continue
            if msg.get("v") != ANGLES_VERSION:
                self.wrong_version = msg.get("v")
                continue
            if msg.get("simulated") and not self.accept_simulated:
                continue
            with self._lock:
                self.joints = msg.get("joints", {})
                self.received_ns = time.time_ns()

    def latest(self, max_age_s: float = 0.5) -> tuple[dict[str, float], dict[str, float]]:
        """(URDF angles in rad, dashboard angles in deg) of the joints with a fresh reading counted from the user's
        homing or reference; empty while the stream is silent."""
        with self._lock:
            joints, at = dict(self.joints), self.received_ns
        if time.time_ns() - at > max_age_s * 1e9:
            return {}, {}
        q, deg = {}, {}
        for j, s in joints.items():
            if j in R.ARM_JOINTS and s.get("urdf_deg") is not None and (s.get("homed") or s.get("referenced")):
                q[j], deg[j] = math.radians(s["urdf_deg"]), float(s["deg"])
        return q, deg

    def status(self) -> str:
        if self.wrong_version is not None:
            return f"dashboard angles: format v{self.wrong_version}, this reads v{ANGLES_VERSION}"
        q, _ = self.latest()
        if q:
            return f"dashboard angles: {len(q)} joints"
        silent = "never heard" if not self.received_ns else "silent"
        return f"dashboard angles: {silent} on :{self.port} (a dashboard from robotic-arm 732ce27 or later sends them)"

    def close(self) -> None:
        self._stop.set()
        self.sock.close()


def live_frames(angles: DashboardAngles | None = None, urdf_map: dict | None = None
                ) -> Iterator[tuple[float, dict, dict | None]]:
    """The lab's stream (configs/mocap.toml): every body seen in the last STALE_S, FPS times a second, beside the
    dashboard's angles when `angles` listens for them. Where the dashboard gives a joint both angles, its map is
    written into `urdf_map` (offset = URDF - direction x angle), so the text reads OptiTrack in the same degrees."""
    from simgap.mocap.logger import MocapLogger

    with MocapLogger(client_id="simgap-mocap-view") as log:
        start = time.monotonic()
        while True:
            now = time.time_ns()
            bodies = {b: R.pose(pos, rot) for b, (t_ns, pos, rot) in log.latest().items()
                      if now - t_ns < STALE_S * 1e9}
            q_enc = None
            if angles is not None:
                q_enc, deg = angles.latest()
                if urdf_map is not None:
                    for j, value in deg.items():
                        direction = urdf_map.get(j, (0.0, 1.0))[1]
                        urdf_map[j] = (math.degrees(q_enc[j]) - direction * value, direction)
            yield time.monotonic() - start, bodies, q_enc
            time.sleep(1.0 / FPS)


def replay_frames(session_dir: Path, trial: str, speed: float, loop: bool) -> Iterator[tuple[float, dict, dict]]:
    """A recorded trial at `speed` x real time, its encoder (interpolated) beside its OptiTrack poses."""
    session = json.loads((session_dir / "session.json").read_text())
    frames = list(R.trial_frames(session_dir / trial, session))
    if not frames:
        raise SystemExit(f"{session_dir / trial}: no OptiTrack poses with the base inside the encoder's span")
    while True:
        start, t0, shown = time.monotonic(), frames[0][0], -1.0
        for t, s in frames:
            at = (t - t0) / speed
            if at - shown < 1.0 / FPS:
                continue
            ahead = at - (time.monotonic() - start)
            if ahead > 0:
                time.sleep(ahead)
            shown = at
            yield t - t0, s.bodies, s.q
        if not loop:
            return


# ---- still poses, for registering without the encoders ---------------------------------------------------------------

STILL_MM, STILL_DEG = 0.5, 0.2   # a snapshot whose bodies scatter more than this was taken while moving


def capture(seconds: float) -> dict[str, dict]:
    """Every body's mean pose over `seconds` of the lab's stream, and how much it scattered."""
    from simgap.mocap.logger import MocapLogger

    with MocapLogger(client_id="simgap-mocap-snap") as log:
        log.begin()
        time.sleep(seconds)
        rows = log.end()
    out = {}
    for body in R.BODIES:
        mine = np.flatnonzero(rows["body"] == body)
        if len(mine) < 3:
            continue
        Ts = [R.pose(rows["pos"][i], rows["quat"][i]) for i in mine]
        mean = R.mean_pose(Ts)
        out[body] = {"T": mean.tolist(), "n": len(mine),
                     "pos_sd_mm": float(np.linalg.norm(np.std([T[:3, 3] for T in Ts], axis=0)) * 1e3),
                     "rot_sd_deg": float(np.sqrt(np.mean([R.angle_deg(mean[:3, :3].T @ T[:3, :3]) ** 2 for T in Ts])))}
    return out


def parse_angles(text: str | None) -> dict[str, float]:
    """'base_yaw=31.2,shoulder_pitch=-20' -> arm degrees; every joint not named is at its preset, 0."""
    angles = {j: 0.0 for j in R.ARM_JOINTS}
    for part in filter(None, (text or "").replace(" ", "").split(",")):
        name, _, value = part.partition("=")
        if name not in angles:
            raise SystemExit(f"no joint {name!r}: one of {', '.join(R.ARM_JOINTS)}")
        angles[name] = float(value)
    return angles


def settings_map() -> dict[str, tuple[float, float]]:
    """(urdf_offset_deg, urdf_direction) per joint, from the pinned robotic-arm's saved settings."""
    from robotic_arm.settings import load

    s = load()
    return {j: (float(s.joint(j).urdf_offset()), float(s.joint(j).urdf_dir())) for j in R.ARM_JOINTS}


def snapshot_samples(snaps: list[dict], urdf_map: dict[str, tuple[float, float]]) -> list[R.Sample]:
    return [R.Sample({b: np.array(v["T"]) for b, v in s["bodies"].items()},
                     {j: math.radians(urdf_map[j][0] + urdf_map[j][1] * s["arm_deg"][j]) for j in R.ARM_JOINTS})
            for s in snaps]


def cmd_snap(args) -> None:
    path = Path(args.to)
    snaps = json.loads(path.read_text()) if path.exists() else []
    angles = parse_angles(args.angles)
    bodies = capture(args.seconds)
    moving = {b: v for b, v in bodies.items() if v["pos_sd_mm"] > STILL_MM or v["rot_sd_deg"] > STILL_DEG}
    for b in R.BODIES:
        v = bodies.get(b)
        print(f"  {b:10s} " + ("NOT SEEN" if v is None else f"{v['n']:4d} poses  scatter {v['pos_sd_mm']:.3f} mm "
                                                           f"{v['rot_sd_deg']:.3f} deg"))
    if "base" not in bodies or "upper_arm" not in bodies:
        raise SystemExit("not kept: the base and the upper arm must both be seen")
    if moving and not args.force:
        raise SystemExit(f"not kept: {', '.join(moving)} moved during the capture; hold the arm still and retake")
    snaps.append({"arm_deg": angles, "bodies": bodies, "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snaps, indent=1) + "\n")
    named = {j: v for j, v in angles.items() if v}
    print(f"kept snapshot {len(snaps)} in {path}: " + (", ".join(f"{j} {v:g}" for j, v in named.items()) or "preset"))


def register_snapshots(path: Path, out: Path) -> R.Registration:
    snaps = json.loads(path.read_text())
    urdf_map = settings_map()
    reg = R.solve(snapshot_samples(snaps, urdf_map), R.ArmFK(), source={
        "snapshots": str(path), "moments": len(snaps), "urdf_map": urdf_map,
        "robotic_arm_commit": _submodule_commit()})
    reg.save(out)
    return reg


def _submodule_commit() -> str:
    import subprocess

    try:
        return subprocess.run(["git", "-C", str(REPO / "third_party" / "robotic-arm"), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def tilt_deg(reg: R.Registration, base_pose: np.ndarray, up=(0.0, 1.0, 0.0)) -> float:
    """How far base_link's Z leans from Motive's up (Y): near 0 for a base flat on a level table."""
    z = (base_pose @ reg.A["base"])[:3, 2]
    return math.degrees(math.acos(np.clip(np.dot(z, up), -1.0, 1.0)))


# ---- the commands ----------------------------------------------------------------------------------------------------


def register_natnet(out: Path) -> R.Registration:
    """Each body's place on its link from its balls: Motive's definitions (asked over NatNet, kept raw beside the
    registration) matched against robotic-arm's markers.json. No motion needed."""
    from robotic_arm.kinematics import load_markers

    from simgap.mocap import natnet

    info, defs = natnet.query()
    motive = {b: defs[f"arm_{b}"].markers for b in R.BODIES if f"arm_{b}" in defs}
    missing = [b for b in R.BODIES if b not in motive]
    if missing:
        raise SystemExit(f"Motive has no definition for {', '.join(f'arm_{b}' for b in missing)}")
    ours = {b: {m.name: np.array(m.centre()) for m in load_markers() if m.link == link} for b, link in R.BODIES.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = {"motive": info, "bodies": {n: {"id": d.id, "markers_m": d.markers.tolist(), "marker_names": d.marker_names}
                                      for n, d in defs.items()}, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out.parent / "motive_bodies.json").write_text(json.dumps(raw, indent=1, default=list) + "\n")
    reg = R.from_balls(motive, ours, source={"natnet": raw["motive"], "robotic_arm_commit": _submodule_commit(),
                                             "urdf_map": settings_map()})
    reg.save(out)
    return reg


def cmd_register(args) -> None:
    if args.natnet:
        out = Path(args.out) if args.out else RUNS / time.strftime("%Y-%m-%d_natnet") / "registration.json"
        reg = register_natnet(out)
        print(f"registered from Motive's ball layouts and markers.json -> {out}")
        for body, f in reg.fit.items():
            balls = ", ".join(f"{n} {m:.1f}" for n, m in f["miss_mm"].items())
            print(f"  {body:10s} rms {f['rms_mm']:.1f} mm (next labelling {f['next_labelling_rms_mm']:.1f})  "
                  f"each ball's miss (mm): {balls}")
        print("valid while Motive's body definitions and the glued balls stay as they are")
        return
    if args.snapshots:
        path = Path(args.snapshots)
        out = Path(args.out) if args.out else path.with_name("registration.json")
        reg = register_snapshots(path, out)
        snaps = json.loads(path.read_text())
        print(f"registered from {len(snaps)} still poses -> {out}")
        for body, f in reg.fit.items():
            print(f"  {body:10s} rotation {f['rot_median_deg']:.2f} deg median, {f['rot_max_deg']:.2f} max   "
                  f"position {f['pos_median_mm']:.1f} mm median, {f['pos_max_mm']:.1f} max")
        print(f"  base_link's Z leans {tilt_deg(reg, np.array(snaps[0]['bodies']['base']['T'])):.1f} deg from "
              "Motive's up (a level table: near 0)")
        print("valid while Motive's body definitions stay as they are")
        return
    if not args.session:
        raise SystemExit("register needs --natnet (the balls), --session (recorded E1 sweeps) or --snapshots")
    session_dir = Path(args.session)
    session = json.loads((session_dir / "session.json").read_text())
    samples, used = R.session_samples(session_dir)
    if not used:
        raise SystemExit(f"{session_dir}: no base_yaw or shoulder_pitch sweep trial with OptiTrack poses "
                         "(record them with `simgap.record.e1 run ... --only sweep`)")
    reg = R.solve(samples, R.ArmFK(), source={
        "session": session_dir.name, "trials": used, "moments": len(samples),
        "robotic_arm_commit": session.get("robotic_arm_commit"), "mocap": session.get("mocap"),
        "urdf_map": R._urdf_map(session)})
    out = Path(args.out) if args.out else RUNS / session_dir.name / "registration.json"
    reg.save(out)
    print(f"registered from {', '.join(used)} ({len(samples)} moments) -> {out}")
    for body, f in reg.fit.items():
        print(f"  {body:10s} {f['moments']:5d} moments   rotation {f['rot_median_deg']:.2f} deg median, "
              f"{f['rot_max_deg']:.2f} max   position {f['pos_median_mm']:.1f} mm median, {f['pos_max_mm']:.1f} max")
    print("valid while Motive's body definitions stay as they are")


def _registration(path: str | None, session_dir: Path | None) -> tuple[R.Registration, Path]:
    p = Path(path) if path else (RUNS / session_dir.name / "registration.json" if session_dir else None)
    if p is None or not p.exists():
        raise SystemExit(f"no registration at {p}: run `simgap.mocap.view register --session <session>` first")
    return R.Registration.load(p), p


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("snap", help="keep 1 s of the bodies' poses at a still pose, with the dashboard's angles")
    p.add_argument("--to", required=True, help="the snapshots file, e.g. runs/mocap/2026-12-06_live/snapshots.json")
    p.add_argument("--angles", help="arm degrees as the dashboard shows them, e.g. base_yaw=31.2; the rest at 0")
    p.add_argument("--seconds", type=float, default=1.0)
    p.add_argument("--force", action="store_true", help="keep it even if a body moved")
    p = sub.add_parser("register", help="where each Motive body sits on its link")
    p.add_argument("--session", help="from a recorded session's E1 sweeps")
    p.add_argument("--snapshots", help="from still poses (snap): the preset, base_yaw moved, the shoulder moved")
    p.add_argument("--natnet", action="store_true", help="from the balls: Motive's definitions against markers.json")
    p.add_argument("--out", help="default: beside the snapshots, or runs/mocap/<session>/registration.json")
    p = sub.add_parser("live", help="the lab's stream, live, beside the dashboard's angles")
    p.add_argument("--registration", required=True)
    p.add_argument("--angles-port", type=int, default=ANGLES_PORT,
                   help=f"where robotic-arm's dashboard sends its angles (default {ANGLES_PORT}; 0: no encoder ghost)")
    p.add_argument("--accept-simulated", action="store_true", help="take angles from a --fake dashboard too")
    p = sub.add_parser("replay", help="a recorded trial, with its encoder as the ghost")
    p.add_argument("--session", required=True)
    p.add_argument("--trial", required=True)
    p.add_argument("--registration", help="default: runs/mocap/<session>/registration.json")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--loop", action="store_true")
    args = parser.parse_args(argv)
    if args.cmd == "register":
        return cmd_register(args)
    if args.cmd == "snap":
        return cmd_snap(args)
    if args.cmd == "live":
        reg, path = _registration(args.registration, None)
        urdf_map = {j: tuple(v) for j, v in reg.source.get("urdf_map", {}).items()}
        angles = DashboardAngles(args.angles_port, args.accept_simulated) if args.angles_port else None
        frames, title = live_frames(angles, urdf_map), f"live, registration {path.parent.name}"
        status = angles.status if angles else None
    else:
        session_dir = Path(args.session)
        reg, path = _registration(args.registration, session_dir)
        session = json.loads((session_dir / "session.json").read_text())
        frames, urdf_map = replay_frames(session_dir, args.trial, args.speed, args.loop), R._urdf_map(session)
        title, status = f"replay {args.trial}", None
    show(frames, Tracker(reg, R.ArmFK()), urdf_map, title, status)   # live_frames updates urdf_map in place


if __name__ == "__main__":
    main()
