"""The delta action model's data (M3, docs/methods.md): the DR policy's training runs on the arm as clips the sim can
replay, with OptiTrack's joint angles as the real state.

    uv run python -m simgap.methods.delta_data --session data/2026-12-08_e2 --out runs/delta/clips_2026-12-08.npz

For each training trial (meta.json split "train"; a test trial is never read, AGENTS.md "Data"):
- The commands the arm accepted, replayed through the sim's ramp (`simgap.record.replay`): `ctrl`, the servo's target
  every physics step. This is a_real, what ASAP's delta model adds Δ to. Δ goes after the ramp (the user's call,
  Dec 8), where ASAP adds it to the PD target.
- OptiTrack's joint angles (`simgap.mocap.angles`), its arrival times moved onto the encoders' clock by the session's
  sync moves, read every 10 ms, smoothed and differentiated by a local quadratic fit (SG_HALF either side): q_real and
  qd_real. Gaps up to GAP_FILL_S are bridged. Longer ones are not valid, nor are Motive's misreads: moments a pair's
  rotation is more than OFF_AXIS_DEG off its two axes, or a joint is more than MISREAD_DEG from where OptiTrack
  usually puts it against its encoder over the trial. Each joint is valid or not on its own.
- The encoders' angles and the nominal sim's (the replay's), for comparison.

Everything is on a grid of the sim's control step (POLICY_DT, 20 ms) that falls on physics steps of the replay, so the
env replays `ctrl` exactly: step k of a clip applies ctrl[k] (one row per physics step) and should end at q_real[k + 1].
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from simgap.mocap import angles as A
from simgap.mocap import register as R
from simgap.record import replay
from simgap.sim import constants as C

REPO = Path(__file__).resolve().parents[3]
JOINTS = C.DRIVEN + C.WRIST                    # the six arm joints, tasks.POSE_JOINTS' order
SUB = round(C.POLICY_DT / C.TIMESTEP)          # physics steps per control step: 10
FINE = SUB // 2                                # q_real is read every FINE physics steps: 10 ms
SG_HALF = 4                                    # the smoothing fit spans 2 * SG_HALF + 1 readings: 90 ms
GAP_FILL_S = 0.05                              # OptiTrack gaps up to this long are bridged
OFF_AXIS_DEG = 5.0                             # a pair further off its two axes than this is a misread [DESIGN]
# A joint whose OptiTrack-minus-encoder gap is further than this from its median over the trial is a misread. Motive
# can fit a body confidently at a wrong turn: at the end of train-1 (r1), with the wrist folded, it put the forearm
# 17 deg off in roll for 8 s at 0.8 mm tracking error, pair residual unchanged. [DESIGN]
MISREAD_DEG = 10.0


def savgol(y: np.ndarray, dt: float, half: int = SG_HALF) -> tuple[np.ndarray, np.ndarray]:
    """y smoothed, and its rate, by a quadratic fit over 2 * half + 1 samples around each (Savitzky-Golay), along axis
    0. NaN wherever the window touches a NaN or runs off either end."""
    x = np.arange(-half, half + 1, dtype=float)
    coef = np.linalg.pinv(np.vander(x, 3, increasing=True))     # rows: value, slope, curvature at x = 0
    out = []
    for row, scale in ((coef[0], 1.0), (coef[1], 1.0 / dt)):
        s = np.full(y.shape, np.nan)
        for c in range(y.shape[1]):
            s[half:-half, c] = np.convolve(y[:, c], row[::-1], mode="valid") * scale
        out.append(s)
    return out[0], out[1]


def bridge(y: np.ndarray, max_gap: int) -> np.ndarray:
    """NaN runs of at most max_gap samples (inside the series) filled linearly, per column."""
    y = y.copy()
    for c in range(y.shape[1]):
        bad = np.isnan(y[:, c])
        if not bad.any() or bad.all():
            continue
        edges = np.flatnonzero(np.diff(np.concatenate([[0], bad.astype(np.int8), [0]])))
        for a, b in zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True):
            if a > 0 and b < len(y) and b - a <= max_gap:
                y[a:b, c] = np.interp(np.arange(a, b), [a - 1, b], [y[a - 1, c], y[b, c]])
    return y


def clip(session: Path, trial: str, reg_path: Path, shift_ns: int) -> dict[str, np.ndarray]:
    """One trial as a clip on the control grid."""
    reg, fk = R.Registration.load(reg_path), R.ArmFK()
    rec = replay.load_trial(session, trial)
    rp = replay.replay(rec)
    assert rp.ctrl is not None
    with np.load(session / trial / "policy.npz") as f:
        t_policy = f["t_ns"]
    dt_ns = C.TIMESTEP * 1e9
    first = math.ceil((t_policy[0] - rp.t0_ns) / dt_ns)
    last = math.floor((t_policy[-1] - rp.t0_ns) / dt_ns)
    steps = (last - first) // SUB                      # control steps with a whole row of ctrl and an end state
    fine = first + FINE * np.arange(steps * (SUB // FINE) + 1)
    t_fine = (rp.t0_ns + fine * dt_ns).astype(np.int64)
    grid = slice(0, None, SUB // FINE)

    q_enc_fine = np.column_stack([A.encoder_urdf(rec, j, t_fine) for j in JOINTS])
    guess = dict(zip(JOINTS, q_enc_fine[0], strict=True))
    a = A.trial_angles(session / trial, t_fine, reg, fk, guess, shift_ns)
    q = A.unwrap_near(a.q[:, : len(JOINTS)], q_enc_fine)           # R.ARM_JOINTS is JOINTS' order
    off = np.repeat(a.off_axis_deg, 2, axis=1)                        # each pair's residual, for both its joints
    q[~(off <= OFF_AXIS_DEG)] = np.nan
    gap = q - q_enc_fine
    q[np.abs(gap - np.nanmedian(gap, axis=0)) > math.radians(MISREAD_DEG)] = np.nan
    q = bridge(q, round(GAP_FILL_S / (FINE * C.TIMESTEP)))
    q_s, qd_s = savgol(q, FINE * C.TIMESTEP)

    sim_end = np.column_stack([np.radians(rec.to_urdf(j, rp.q_sim[j])) for j in JOINTS])   # state at each step's end
    # One row of ctrl per grid point, like the states; the last row only pads (no step starts there).
    rows = rp.ctrl[first: first + (steps + 1) * SUB, : len(JOINTS)]
    rows = np.concatenate([rows, np.repeat(rows[-1:], (steps + 1) * SUB - len(rows), axis=0)])
    ctrl = rows.reshape(steps + 1, SUB, len(JOINTS))
    return {
        "t_ns": t_fine[grid], "q_real": q_s[grid], "qd_real": qd_s[grid], "q_enc": q_enc_fine[grid],
        "q_sim": sim_end[fine[grid] - 1], "ctrl": ctrl, "off_axis_deg": a.off_axis_deg[grid],
    }


def trials(session: Path) -> list[str]:
    """The session's E2 training trials of the DR policy, in name order. A stopped trial is left out."""
    out = []
    for p in sorted(session.iterdir()):
        meta_path = p / "meta.json"
        if not meta_path.exists() or p.name.endswith("_stopped"):
            continue
        meta = json.loads(meta_path.read_text())
        if meta.get("experiment") == "E2" and meta.get("split") == "train" and meta.get("method") == "dr":
            out.append(p.name)
    return out


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=False).stdout.strip()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--registration", type=Path, help="default: the newest not marked _old")
    parser.add_argument("--trials", nargs="*", help="default: every DR training trial")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    reg_path = args.registration or A.latest_registration()
    reg, fk = R.Registration.load(reg_path), R.ArmFK()
    syncs = sorted(p.name for p in args.session.iterdir() if p.name.startswith("sync_"))
    shifts = [A.sync_offset(args.session, s, reg, fk)[0] for s in syncs]
    if not shifts:
        raise SystemExit(f"{args.session} has no sync move: the two clocks cannot be lined up")
    shift_ns = round(float(np.median(shifts)) * 1e6)
    print(f"OptiTrack arrives {shift_ns / 1e6:+.0f} ms after the encoders (sync moves: {shifts})")

    names = args.trials or trials(args.session)
    with ProcessPoolExecutor(args.workers) as pool:
        clips = list(pool.map(clip, [args.session] * len(names), names, [reg_path] * len(names),
                              [shift_ns] * len(names)))
    starts = np.cumsum([0] + [len(c["q_real"]) for c in clips])
    out = {k: np.concatenate([c[k] for c in clips]) for k in clips[0]}
    fields: dict[str, Any] = {
        **out, "starts": starts, "names": np.array(names), "joints": np.array(JOINTS), "shift_ns": shift_ns,
        "control_dt": C.POLICY_DT, "physics_dt": C.TIMESTEP, "session": str(args.session),
        "registration": str(reg_path), "commit": _git("rev-parse", "HEAD"),
        "robotic_arm_commit": _git("-C", "third_party/robotic-arm", "rev-parse", "HEAD"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **fields)
    summary(out, names, starts)
    print(f"-> {args.out}")


def summary(c: dict[str, np.ndarray], names: list[str], starts: np.ndarray) -> None:
    """How much is valid, and how far OptiTrack is from the encoders and from the nominal sim, per joint."""
    valid = np.isfinite(c["q_real"]) & np.isfinite(c["qd_real"])
    n = len(c["q_real"])
    print(f"{len(names)} clips, {n} control steps ({n * C.POLICY_DT / 60:.1f} min)")
    print(f"{'joint':15s} {'valid':>6s} {'real-enc mean':>14s} {'|real-enc| p95':>15s} {'real-sim RMS':>13s} "
          f"{'enc-sim RMS':>12s}")
    for i, j in enumerate(JOINTS):
        v = valid[:, i]
        re = np.degrees(c["q_real"][v, i] - c["q_enc"][v, i])
        rs = np.degrees(c["q_real"][v, i] - c["q_sim"][v, i])
        es = np.degrees(c["q_enc"][:, i] - c["q_sim"][:, i])
        print(f"{j:15s} {v.mean():6.1%} {re.mean():+13.2f}° {np.percentile(np.abs(re), 95):14.2f}° "
              f"{np.sqrt(np.mean(rs ** 2)):12.2f}° {np.sqrt(np.mean(es ** 2)):11.2f}°")
    off = c["off_axis_deg"]
    for k, pair in enumerate(A.CHAIN_BODIES):
        o = off[:, k][np.isfinite(off[:, k])]
        if len(o):
            print(f"  {pair[0]}->{pair[1]} off-axis: median {np.median(o):.2f}°, p99 {np.percentile(o, 99):.2f}°, "
                  f"over {OFF_AXIS_DEG}° {np.mean(o > OFF_AXIS_DEG):.2%}")


if __name__ == "__main__":
    main()
