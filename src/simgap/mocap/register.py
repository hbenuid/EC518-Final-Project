"""Where each Motive body sits on its link, and the arm's joint angles from the tracked links (docs/mocap.md).

Motive's rigid-body frames are its own, set when a body is defined, not the URDF's link frames. The registration finds,
for each body, the fixed transform A = T_body<-link. Then T_world<-link = X_body A, with X_body the pose Motive streams.

It is solved from moments where the encoder angles q are known, with base_yaw and the shoulder each moved through a
range (the E1 axis sweeps do this). For each moment k: X_base A_base F(q_k) = X_upper A_upper, with F(q) the URDF's
upper_arm_link in base_link (forward kinematics). That is the robot-world/hand-eye problem B_k Y = Z F_k (B_k =
X_base^-1 X_upper, Y = A_upper, Z = A_base), solved in closed form as Shah (2013) does: the rotations from the null
space of a stacked linear system, then the translations by least squares. The forearm's and the tip's A then follow
from the base's by averaging over the moments.

Once registered, each tracked link's pose is known in base_link's frame, and `joint_angles` reads the two joints
between each pair of tracked links from their relative rotation. Each pair's axes are perpendicular, so the split is
well conditioned; what rotation is left off the two axes is reported as the pair's off-axis residual.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# configs/mocap.toml's body names, and the link each is glued on (robotic-arm cad/robot/markers.json).
BODIES = {"base": "base_link", "upper_arm": "upper_arm_link", "forearm": "forearm_link", "tip": "wrist_roll_link"}
ARM_JOINTS = ("base_yaw", "shoulder_pitch", "elbow_pitch", "forearm_roll", "wrist_pitch", "wrist_roll")
DRIVEN = ("base_yaw", "shoulder_pitch", "elbow_pitch")
HELD = ("forearm_roll", "wrist_pitch", "wrist_roll")
# The two joints between each pair of tracked links.
CHAINS = (("base_link", "upper_arm_link", ("base_yaw", "shoulder_pitch")),
          ("upper_arm_link", "forearm_link", ("elbow_pitch", "forearm_roll")),
          ("forearm_link", "wrist_roll_link", ("wrist_pitch", "wrist_roll")))
MIN_RANGE_DEG = 10.0   # base_yaw and the shoulder must each move at least this much for the solve to be determined


# ---- rigid transforms (4x4, metres) --------------------------------------------------------------------------------


def pose(pos, quat_xyzw) -> np.ndarray:
    """A 4x4 from a position and a unit quaternion (x, y, z, w), as Motive streams them."""
    x, y, z, w = np.asarray(quat_xyzw, float) / np.linalg.norm(quat_xyzw)
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = pos
    return T


def inv(T: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def rot_log(R: np.ndarray) -> np.ndarray:
    """The rotation vector (axis x angle, rad) of R."""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = math.acos(c)
    if angle < 1e-7:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    if angle > math.pi - 1e-4:   # near a half turn: the axis from (R + I) / 2 = a a^T (its sign is arbitrary there)
        B = (R + np.eye(3)) / 2.0
        k = int(np.argmax(np.diag(B)))
        axis = B[:, k] / math.sqrt(max(B[k, k], 1e-12))
        return axis / np.linalg.norm(axis) * angle
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w * angle / (2.0 * math.sin(angle))


def angle_deg(R: np.ndarray) -> float:
    return math.degrees(math.acos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))


def project_so3(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    return U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def mean_pose(Ts: list[np.ndarray]) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = project_so3(sum((T[:3, :3] for T in Ts), np.zeros((3, 3))))
    out[:3, 3] = np.mean([T[:3, 3] for T in Ts], axis=0)
    return out


# ---- the arm's forward kinematics ----------------------------------------------------------------------------------


class ArmFK:
    """The URDF arm's link frames in base_link's frame (MuJoCo, the sim's own model), for joint angles in rad."""

    def __init__(self):
        import mujoco

        from simgap.sim import scene

        self._kinematics = mujoco.mj_kinematics
        self.model = scene.arm("all").compile()   # base_link is the world body: its frame is the origin
        self.data = mujoco.MjData(self.model)
        self._adr = {j: int(self.model.joint(j).qposadr[0]) for j in ARM_JOINTS}
        self.links = {self.model.body(i).name: i for i in range(1, self.model.nbody)}
        self.parent = {name: ("base_link" if self.model.body_parentid[i] == 0 else
                              self.model.body(int(self.model.body_parentid[i])).name) for name, i in self.links.items()}
        site = self.model.site("tip")
        self.tool0 = (self.model.body(int(site.bodyid[0])).name, np.array(site.pos, float))

    def __call__(self, q: dict[str, float]) -> dict[str, np.ndarray]:
        d = self.data
        d.qpos[:] = 0.0
        for j, v in q.items():
            if j in self._adr:
                d.qpos[self._adr[j]] = v
        self._kinematics(self.model, d)
        out = {"base_link": np.eye(4)}
        for name, i in self.links.items():
            T = np.eye(4)
            T[:3, :3] = d.xmat[i].reshape(3, 3)
            T[:3, 3] = d.xpos[i]
            out[name] = T
        return out


# ---- the registration -----------------------------------------------------------------------------------------------


@dataclass
class Sample:
    """One moment: each body's pose as Motive streams it (4x4, Motive's frame) and every arm joint's URDF angle."""

    bodies: dict[str, np.ndarray]
    q: dict[str, float]


@dataclass
class Registration:
    A: dict[str, np.ndarray]                        # body name -> T_body<-link
    held: dict[str, float]                          # the held joints' URDF angles while registering (rad)
    fit: dict[str, dict] = field(default_factory=dict)   # per body: how well the moments (or the balls) agree
    source: dict = field(default_factory=dict)
    start: dict[str, float] = field(default_factory=dict)            # every joint at the first moment (rad)

    def to_json(self) -> dict:
        return {"A": {b: np.round(T, 9).tolist() for b, T in self.A.items()}, "held_rad": self.held,
                "start_rad": self.start, "fit": self.fit, "source": self.source}

    @classmethod
    def from_json(cls, d: dict) -> Registration:
        return cls({b: np.array(T, float) for b, T in d["A"].items()}, d.get("held_rad", {}), d.get("fit", {}),
                   d.get("source", {}), d.get("start_rad", {}))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> Registration:
        return cls.from_json(json.loads(Path(path).read_text()))


def _hand_eye(B: list[np.ndarray], F: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Y, Z with B_k Y = Z F_k for every k, closed form (Shah 2013). Returns (Y, Z)."""
    I3 = np.eye(3)
    K = np.zeros((18, 18))
    for b, f in zip(B, F, strict=True):
        rows = np.hstack([np.kron(I3, b[:3, :3]), -np.kron(f[:3, :3].T, I3)])   # column-major vec
        K += rows.T @ rows
    v = np.linalg.eigh(K)[1][:, 0]
    Y, Z = v[:9].reshape(3, 3, order="F"), v[9:].reshape(3, 3, order="F")
    scale = np.sign(np.linalg.det(Y)) / abs(np.linalg.det(Y)) ** (1.0 / 3.0)
    Ry, Rz = project_so3(Y * scale), project_so3(Z * scale)
    M = np.vstack([np.hstack([b[:3, :3], -I3]) for b in B])
    rhs = np.concatenate([Rz @ f[:3, 3] - b[:3, 3] for b, f in zip(B, F, strict=True)])
    t = np.linalg.lstsq(M, rhs, rcond=None)[0]
    Yt, Zt = np.eye(4), np.eye(4)
    Yt[:3, :3], Yt[:3, 3] = Ry, t[:3]
    Zt[:3, :3], Zt[:3, 3] = Rz, t[3:]
    return Yt, Zt


def solve(samples: list[Sample], fk: ArmFK, source: dict | None = None) -> Registration:
    """Each body's T_body<-link from moments with known joint angles. Needs base and upper_arm in every moment used,
    and base_yaw and shoulder_pitch each over at least MIN_RANGE_DEG."""
    both = [s for s in samples if "base" in s.bodies and "upper_arm" in s.bodies]
    for j in ("base_yaw", "shoulder_pitch"):
        values = [s.q[j] for s in both]
        span = math.degrees(max(values) - min(values)) if values else 0.0
        if span < MIN_RANGE_DEG:
            raise ValueError(f"{j} moved only {span:.1f} deg while base and upper_arm were tracked: move it at least "
                             f"{MIN_RANGE_DEG:g} deg (the E1 axis sweeps do)")
    frames = [fk(s.q) for s in both]
    A_upper, A_base = _hand_eye([inv(s.bodies["base"]) @ s.bodies["upper_arm"] for s in both],
                                [f["upper_arm_link"] for f in frames])
    A = {"base": A_base, "upper_arm": A_upper}
    for body in ("forearm", "tip"):
        link = BODIES[body]
        ks = [k for k, s in enumerate(both) if body in s.bodies]
        if ks:
            A[body] = mean_pose([inv(both[k].bodies[body]) @ both[k].bodies["base"] @ A_base @ frames[k][link]
                                 for k in ks])
    fit = {}
    for body, Ab in A.items():
        if body == "base":
            continue
        link = BODIES[body]
        rot, pos = [], []
        for s, f in zip(both, frames, strict=True):
            if body in s.bodies:
                predicted = s.bodies["base"] @ A_base @ f[link]
                measured = s.bodies[body] @ Ab
                rot.append(angle_deg(predicted[:3, :3].T @ measured[:3, :3]))
                pos.append(np.linalg.norm(predicted[:3, 3] - measured[:3, 3]) * 1e3)
        fit[body] = {"moments": len(rot), "rot_median_deg": float(np.median(rot)), "rot_max_deg": float(np.max(rot)),
                     "pos_median_mm": float(np.median(pos)), "pos_max_mm": float(np.max(pos))}
    held = {j: float(np.median([s.q[j] for s in both])) for j in HELD if all(j in s.q for s in both)}
    return Registration(A, held, fit, source or {}, dict(both[0].q))


def _kabsch(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """The rigid transform T with Q ~ T P (rows are points)."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    Rm = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rm, qc - Rm @ pc
    return T


def from_balls(motive: dict[str, np.ndarray], ours: dict[str, dict[str, np.ndarray]], source: dict | None = None
               ) -> Registration:
    """Each body's T_body<-link from its balls: where Motive's definition puts them in the body's frame (`motive`,
    body -> (n, 3) m) against where robotic-arm's markers.json puts them on the link (`ours`, body -> ball name ->
    centre, m). The labelling is not known, so every one is tried and the closest fit kept; `fit` gives it, the next
    best (how unambiguous it was) and each ball's miss, which is how far markers.json's spot or glue is off."""
    A, fit = {}, {}
    for body, M in motive.items():
        names = list(ours[body])
        C = np.array([ours[body][n] for n in names])
        if len(C) != len(M):
            raise ValueError(f"{body}: Motive has {len(M)} balls, markers.json {len(C)}")
        tries = []
        for perm in itertools.permutations(range(len(C))):
            T = _kabsch(C[list(perm)], M)
            miss = np.linalg.norm(C[list(perm)] @ T[:3, :3].T + T[:3, 3] - M, axis=1)
            tries.append((float(np.sqrt(np.mean(miss ** 2))), perm, T, miss))
        tries.sort(key=lambda t: t[0])
        rms, perm, T, miss = tries[0]
        A[body] = T
        fit[body] = {"rms_mm": rms * 1e3, "next_labelling_rms_mm": tries[1][0] * 1e3 if len(tries) > 1 else None,
                     "miss_mm": {names[p]: float(m * 1e3) for p, m in zip(perm, miss, strict=True)}}
    return Registration(A, {}, fit, source or {})


# ---- joint angles from the tracked links --------------------------------------------------------------------------


def chain_angles(R_meas: np.ndarray, parent: str, child: str, joints: tuple[str, str], fk: ArmFK,
                 guess: dict[str, float]) -> tuple[tuple[float, float], float]:
    """The two joints' URDF angles (rad) that best turn `parent` into `child` as measured (R_meas, the child's rotation
    in the parent's frame), by Gauss-Newton from `guess`, and the rotation left over (deg): the off-axis residual."""
    q = dict(guess)
    x = np.array([q.get(joints[0], 0.0), q.get(joints[1], 0.0)])

    def residual(x: np.ndarray) -> np.ndarray:
        q[joints[0]], q[joints[1]] = float(x[0]), float(x[1])
        f = fk(q)
        return rot_log((f[parent][:3, :3].T @ f[child][:3, :3]).T @ R_meas)

    r = residual(x)
    for _ in range(10):
        eps = 1e-6
        J = np.column_stack([(residual(x + eps * e) - r) / eps for e in np.eye(2)])
        dx = np.linalg.lstsq(J, -r, rcond=None)[0]
        x = x + dx
        r = residual(x)
        if np.abs(dx).max() < 1e-10:
            break
    return (float(x[0]), float(x[1])), math.degrees(float(np.linalg.norm(r)))


def joint_angles(links: dict[str, np.ndarray], fk: ArmFK, guess: dict[str, float], search: bool = False
                 ) -> tuple[dict[str, float], dict[str, float]]:
    """Joint angles (URDF, rad) from tracked link poses (base_link's frame), for each chain whose two links are both
    tracked; the rest keep `guess`. With `search`, each chain also starts from a grid over both joints and keeps the
    closest fit (two angles can turn one link into another in two ways; a near guess avoids the other one).
    Returns (angles, off-axis residual in deg per chain, keyed by its first joint)."""
    q, off = dict(guess), {}
    grid = np.radians(np.arange(-180.0, 180.0, 45.0))
    for parent, child, joints in CHAINS:
        if parent in links and child in links:
            R = links[parent][:3, :3].T @ links[child][:3, :3]
            starts = [q] + ([q | {joints[0]: a, joints[1]: b} for a in grid for b in grid] if search else [])
            best = min((chain_angles(R, parent, child, joints, fk, s) for s in starts), key=lambda r: r[1])
            (q[joints[0]], q[joints[1]]), off[joints[0]] = best
            for j in joints:   # report each angle in (-180, 180]
                q[j] = math.atan2(math.sin(q[j]), math.cos(q[j]))
    return q, off


# ---- recorded E1 trials ------------------------------------------------------------------------------------------


def _urdf_map(session: dict) -> dict[str, tuple[float, float]]:
    """Each joint's (urdf_offset_deg, urdf_direction) from session.json's copy of the arm's saved settings."""
    out = {}
    for name, s in session["arm_settings"]["joints"].items():
        offset, direction = s.get("urdf_offset_deg"), s.get("urdf_direction")
        out[name] = (0.0 if offset is None else float(offset), 1.0 if direction is None else float(direction))
    return out


def trial_frames(trial: Path, session: dict, max_skew_s: float = 0.02):
    """A recorded trial as moments: at each `base` pose, every body's pose received within max_skew_s of it, and
    every arm joint's URDF angle (rad): the trial's joint from its encoder (interpolated, in the trial's own map),
    the other driven joints at the hold pose, the held joints at the preset (arm 0). Yields (t_s, Sample)."""
    meta = json.loads((trial / "meta.json").read_text())
    if not (trial / "mocap.npz").exists():
        return
    urdf = _urdf_map(session)
    joint, jm = meta["joint"], meta["joint_map"]
    counts_per_deg = 16384 / 360.0 / jm["gear_ratio"]
    enc = np.load(trial / "enc.npz")
    t_enc = enc["t_ns"] / 1e9
    deg = jm["zero_deg"] + jm["sign"] * enc["counts"] / counts_per_deg
    arm_deg = {j: 0.0 for j in ARM_JOINTS} | {k: float(v) for k, v in meta["hold"]["pose_deg"].items()}
    mocap = np.load(trial / "mocap.npz")
    t = mocap["t_ns"] / 1e9
    rows = {b: np.flatnonzero(mocap["body"] == b) for b in BODIES}
    for i in rows["base"]:
        if not t_enc[0] <= t[i] <= t_enc[-1]:
            continue
        bodies = {"base": pose(mocap["pos"][i], mocap["quat"][i])}
        for b in ("upper_arm", "forearm", "tip"):
            r = rows[b]
            if len(r):
                k = r[np.argmin(np.abs(t[r] - t[i]))]
                if abs(t[k] - t[i]) <= max_skew_s:
                    bodies[b] = pose(mocap["pos"][k], mocap["quat"][k])
        values = arm_deg | {joint: float(np.interp(t[i], t_enc, deg))}
        q = {j: math.radians(urdf[j][0] + urdf[j][1] * values[j]) for j in ARM_JOINTS}
        yield float(t[i]), Sample(bodies, q)


def session_samples(session_dir: Path, every: int = 5) -> tuple[list[Sample], list[str]]:
    """The moments of a session's base_yaw and shoulder_pitch sweep trials (every `every`th), and the trials used."""
    session = json.loads((session_dir / "session.json").read_text())
    samples, used = [], []
    for trial in sorted(p for p in session_dir.iterdir() if (p / "meta.json").exists()):
        meta = json.loads((trial / "meta.json").read_text())
        if meta.get("joint") in ("base_yaw", "shoulder_pitch") and meta["trajectory"]["kind"] == "sweep":
            frames = [s for _, s in trial_frames(trial, session)]
            if frames:
                samples += frames[::every]
                used.append(trial.name)
    return samples, used
