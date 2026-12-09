"""The arm's joint angles as OptiTrack sees them in a recorded trial (q_mocap, docs/mocap.md), and the clock offset
between OptiTrack's stream and the encoders' (the sync move, docs/data.md).

    uv run python -m simgap.mocap.angles sync --session data/2026-12-08_e2

`trial_angles` reads a trial's mocap.npz at given times: each body's pose nearest in time (within MAX_SKEW_S, on
Motive's frame clock: `pose_times`), through
the registration into base_link's frame, then each tracked pair's two joints from their relative rotation
(`register.joint_angles`). The base does not move, so its pose is the trial's median, not each frame's. A joint is
valid at a moment when both bodies of its pair were seen; where they were not, its angle is NaN.

The sync move steps base_yaw 10 degrees and back. `sync_offset` finds the shift of OptiTrack's pose times that best
lays its base_yaw on the encoder's, a constant offset between the two allowed for. Pose time minus that shift is when
the pose was true on the encoders' clock.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from simgap.mocap import register as R
from simgap.record import replay

REPO = Path(__file__).resolve().parents[3]
REGISTRATIONS = REPO / "runs" / "mocap"
MAX_SKEW_S = 0.015       # a body's pose counts for a moment if received within this of it (120 Hz: 8.3 ms apart)
# Which pair of tracked bodies reads each joint, and that pair's index in R.CHAINS.
PAIR = {"base_yaw": 0, "shoulder_pitch": 0, "elbow_pitch": 1, "forearm_roll": 1, "wrist_pitch": 2, "wrist_roll": 2}
CHAIN_BODIES = (("base", "upper_arm"), ("upper_arm", "forearm"), ("forearm", "tip"))


def latest_registration() -> Path:
    """The newest registration not marked _old, as the recording window picks it."""
    found = sorted(p for p in REGISTRATIONS.glob("*/registration.json") if not p.parent.name.endswith("_old"))
    if not found:
        raise FileNotFoundError(f"no current registration under {REGISTRATIONS}")
    return found[-1]


@dataclass
class Angles:
    """q_mocap at the asked times: URDF rad, NaN where the joint's pair was not both seen."""

    t_ns: np.ndarray                 # (n,) the times asked for, on the encoders' clock
    q: np.ndarray                    # (n, 6) in R.ARM_JOINTS order
    off_axis_deg: np.ndarray         # (n, 3) each pair's rotation left off its two axes; NaN where not seen

    def joint(self, name: str) -> np.ndarray:
        return self.q[:, R.ARM_JOINTS.index(name)]


def _nearest(t: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each time in `at`, the index of the nearest in sorted `t`, and how far it is (same units)."""
    i = np.clip(np.searchsorted(t, at), 1, len(t) - 1)
    left = at - t[i - 1] < t[i] - at
    k = np.where(left, i - 1, i)
    return k, np.abs(t[k] - at)


def pose_times(arrival_ns: np.ndarray, motive_s: np.ndarray) -> np.ndarray:
    """When each pose was taken, on the logging PC's clock: Motive's own frame time, put on our clock by the
    least-delayed frame of the recording. The relay delivers frames in bursts (Dec 8: 5-150 ms after the least-delayed
    one, 21 ms median), so arrival times jitter, while Motive's run every 8.333 ms; what the least-delayed frame still
    took to arrive is in `sync_offset`'s shift."""
    motive_ns = np.round(np.asarray(motive_s, float) * 1e9).astype(np.int64)
    return motive_ns + int(np.min(np.asarray(arrival_ns, np.int64) - motive_ns))


def trial_angles(trial: Path, t_ns: np.ndarray, reg: R.Registration, fk: R.ArmFK, guess: dict[str, float],
                 shift_ns: int = 0) -> Angles:
    """q_mocap at each of `t_ns` (encoders' clock). `guess`: URDF angles near the first moment's (the encoders'), so
    each pair's two angles are found the right way round. `shift_ns`: `sync_offset`'s, taken off the arrival times."""
    t_ns = np.asarray(t_ns, np.int64)
    n = len(t_ns)
    q = np.full((n, len(R.ARM_JOINTS)), np.nan)
    off = np.full((n, len(CHAIN_BODIES)), np.nan)
    path = trial / "mocap.npz"
    if not path.exists():
        return Angles(t_ns, q, off)
    with np.load(path) as f:
        t_m, body, pos, quat = pose_times(f["t_ns"], f["motive_timestamp"]) - shift_ns, f["body"], f["pos"], f["quat"]
    poses: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for b in R.BODIES:
        rows = np.flatnonzero(body == b)
        if len(rows) > 1:
            order = np.argsort(t_m[rows], kind="stable")
            rows = rows[order]
            poses[b] = (t_m[rows], pos[rows], quat[rows])
    if "base" not in poses:
        return Angles(t_ns, q, off)
    _, pb, qb = poses["base"]
    base = R.mean_pose([R.pose(p, x) for p, x in zip(pb[:: max(1, len(pb) // 200)], qb[:: max(1, len(qb) // 200)],
                                                      strict=True)]) @ reg.A["base"]
    to_base = R.inv(base)
    seen: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for b in ("upper_arm", "forearm", "tip"):
        if b in poses and b in reg.A:
            k, gap = _nearest(poses[b][0], t_ns)
            seen[b] = (k, gap <= MAX_SKEW_S * 1e9)
    state = dict(guess)
    for i in range(n):
        links = {"base_link": np.eye(4)}
        for b, (k, ok) in seen.items():
            if ok[i]:
                _, p, x = poses[b]
                links[R.BODIES[b]] = to_base @ R.pose(p[k[i]], x[k[i]]) @ reg.A[b]
        if len(links) == 1:
            continue
        state, residual = R.joint_angles(links, fk, state, search=i == 0)
        for c, (parent, child) in enumerate(CHAIN_BODIES):
            if R.BODIES[child] in links and (parent == "base" or R.BODIES[parent] in links):
                for j, pair in PAIR.items():
                    if pair == c:
                        q[i, R.ARM_JOINTS.index(j)] = state[j]
                off[i, c] = residual[R.CHAINS[c][2][0]]
    return Angles(t_ns, q, off)


def unwrap_near(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """q shifted by whole turns to lie within half a turn of ref (both rad)."""
    return ref + np.arctan2(np.sin(q - ref), np.cos(q - ref))


def encoder_urdf(rec: replay.Recording, joint: str, t_ns: np.ndarray) -> np.ndarray:
    """The joint's encoder angle, URDF rad, interpolated at t_ns."""
    rows = rec.enc["joint"] == joint
    deg = rec.to_urdf(joint, rec.deg(joint, rec.enc["counts"][rows]))
    return np.radians(np.interp(t_ns, rec.enc["t_ns"][rows], deg))


def sync_offset(session: Path, trial: str, reg: R.Registration, fk: R.ArmFK, span_ms: int = 300
                ) -> tuple[float, float, float]:
    """For a sync trial: (the shift, ms, of OptiTrack's pose times onto the encoders' clock; the constant offset
    between the two base_yaw readings, deg; the RMS left, deg). A positive shift means OptiTrack runs late."""
    rec = replay.load_trial(session, trial)
    rows = rec.enc["joint"] == "base_yaw"
    t_enc = rec.enc["t_ns"][rows]
    t = np.arange(t_enc[0], t_enc[-1], 5_000_000)   # every 5 ms
    guess = {j: float(encoder_urdf(rec, j, t[:1])[0]) for j in R.ARM_JOINTS if (rec.enc["joint"] == j).any()}
    a = trial_angles(session / trial, t, reg, fk, guess)
    enc = np.degrees(encoder_urdf(rec, "base_yaw", t))
    moc = np.degrees(a.joint("base_yaw"))
    best = (math.inf, 0.0, 0.0)
    for shift in range(-span_ms, span_ms + 1):
        # OptiTrack shifted by `shift` ms: its reading stamped t + shift is the pose at t.
        m = np.interp(t + shift * 1_000_000, t, moc, left=np.nan, right=np.nan)
        ok = np.isfinite(m)
        d = m[ok] - enc[ok]
        rms = float(np.sqrt(np.mean((d - d.mean()) ** 2)))
        if rms < best[0]:
            best = (rms, float(shift), float(d.mean()))
    return best[1], best[2], best[0]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sync", help="the clock offset from each sync trial of a session")
    s.add_argument("--session", required=True, type=Path)
    s.add_argument("--registration", type=Path, help="default: the newest not marked _old")
    args = parser.parse_args(argv)
    reg = R.Registration.load(args.registration or latest_registration())
    fk = R.ArmFK()
    for trial in sorted(p.name for p in args.session.iterdir() if p.name.startswith("sync_")):
        meta = json.loads((args.session / trial / "meta.json").read_text())
        if meta.get("trajectory", {}).get("kind") != "sync":
            continue
        shift, offset, rms = sync_offset(args.session, trial, reg, fk)
        print(f"{trial}: OptiTrack {shift:+.0f} ms against the encoders, base_yaw offset {offset:+.2f} deg, "
              f"RMS left {rms:.3f} deg")


if __name__ == "__main__":
    main()
