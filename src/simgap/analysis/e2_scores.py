"""E2's scores (docs/project-log.md P8): where each test run's tip settled, by the encoders and by OptiTrack, and the methods
compared target by target, from the raw sessions.

    uv run python -m simgap.analysis.e2_scores                          # the sessions in SESSIONS
    uv run python -m simgap.analysis.e2_scores --json runs/e2_scores.json

A run's **settled distance** is the median, over its hold's last 2 s (ending 60 ms before the hold does), of the tip's
distance from its target: by the encoders through the URDF's forward kinematics (where the policy believed the tip
was), and by OptiTrack's `tip` body through the registration, in the base body's frame (where it was). The tip is the
URDF's tool0 site, on wrist_roll's axis, so the gripper's roll (its drive slipped in Lab 1, docs/project-log.md P8) does not move
it. The **spread** is the RMS of OptiTrack's tip about its mean over the same 2 s: how much the arm still moves while
it should hold still. A run whose tip OptiTrack never saw in that window has no OptiTrack score.

Rounds are a method's runs of a target in the sessions' order (each session's r1, r2, ...). Two methods are compared on
the targets both have an OptiTrack score for, each target's rounds averaged, by the two-sided exact Wilcoxon
signed-rank test: with 7 targets, 7 of 7 one way gives p = 0.016 at best.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from simgap.mocap import angles as A
from simgap.mocap import register as R
from simgap.record import recorder, replay

# Lab 1 (Dec 8) and Lab 2 (Dec 9: two sessions, re-homed after power cuts; 2026-12-09_e2b holds only a rest)
SESSIONS = ("2026-12-08_e2", "2026-12-09_e2", "2026-12-09_e2c")
METHODS = ("nominal", "dr", "dr_delta", "nominal_delta")   # M0, M1, M3, nominal + Δ (docs/methods.md)
SETTLE_S = 2.0          # the hold's last seconds scored
END_MARGIN_NS = 60_000_000   # the window ends this long before the hold does (the next target is not yet sent)
MOTIVE_SHIFT_NS = 12_000_000   # Motive's pose times run this far ahead of the encoders' (angles sync, Dec 9: 12-13 ms)
TRIAL = re.compile(r"e2_pose_(?P<method>.+)_(?P<run>test-\d+)_r(?P<round>\d+)")


@dataclass
class Score:
    session: str
    trial: str
    method: str
    run: str
    enc_mm: float        # settled distance by the encoders
    real_mm: float       # settled distance by OptiTrack (nan: no tip frames in the window)
    spread_mm: float     # OptiTrack's tip about its mean in the window, RMS
    tip_frames: int


class Scorer:
    """Settled distances for test trials, all against one registration."""

    def __init__(self, registration: Path | None = None):
        self.registration = registration or A.latest_registration()
        self.reg, self.fk = R.Registration.load(self.registration), R.ArmFK()
        f0 = self.fk({})
        self.wrl_to_tool0 = R.inv(f0["wrist_roll_link"]) @ f0[self.fk.tool0[0]]
        self.site = np.array([*self.fk.tool0[1], 1.0])

    def tips(self, session: Path, trial: str, a: int | None = None, b: int | None = None
             ) -> tuple[np.ndarray, np.ndarray]:
        """OptiTrack's tip (tool0) in the base's frame, m, (n, 3), and when each was true on the encoders' clock, ns,
        (n,): every frame the tip was seen, or those in [a, b)."""
        with np.load(session / trial / "mocap.npz") as f:
            tm = A.pose_times(f["t_ns"], f["motive_timestamp"]) - MOTIVE_SHIFT_NS
            body, pos, quat = f["body"], f["pos"], f["quat"]
        rows = np.flatnonzero(body == "base")
        base = R.mean_pose([R.pose(pos[i], quat[i]) for i in rows[:: max(1, len(rows) // 200)]]) @ self.reg.A["base"]
        keep = (body == "tip") & np.isfinite(pos).all(1)
        if a is not None:
            keep &= tm >= a
        if b is not None:
            keep &= tm < b
        rows = np.flatnonzero(keep)
        to_base = R.inv(base)
        tips = np.array([(to_base @ R.pose(pos[i], quat[i]) @ self.reg.A["tip"] @ self.wrl_to_tool0 @ self.site)[:3]
                         for i in rows]).reshape(-1, 3)
        return tips, tm[rows]

    def score(self, session: Path, trial: str) -> Score:
        meta = json.loads((session / trial / "meta.json").read_text())
        target = meta["targets"][0]
        end = target["start_ns"] + int(target["hold_s"] * 1e9) - END_MARGIN_NS
        a, b = end - int(SETTLE_S * 1e9), end
        goal = np.array(target["pos"])
        rec = replay.load_trial(session, trial)
        t = np.arange(a, b, 20_000_000)
        q = {j: A.encoder_urdf(rec, j, t) for j in R.ARM_JOINTS}
        enc = [np.linalg.norm((self.fk({j: q[j][i] for j in q})[self.fk.tool0[0]] @ self.site)[:3] - goal)
               for i in range(len(t))]
        tips, _ = self.tips(session, trial, a, b)
        real = spread = float("nan")
        if len(tips):
            real = 1e3 * float(np.median(np.linalg.norm(tips - goal, axis=1)))
            spread = 1e3 * float(np.sqrt(np.mean(np.sum((tips - tips.mean(0)) ** 2, axis=1))))
        m = TRIAL.fullmatch(trial)
        assert m is not None
        return Score(session.name, trial, m["method"], m["run"], 1e3 * float(np.median(enc)), real, spread, len(tips))


def scored_trials(session: Path, methods=METHODS) -> list[str]:
    """The session's finished, unstopped test trials by these methods, by name."""
    out = []
    for p in sorted(session.iterdir()):
        m = TRIAL.fullmatch(p.name)
        if m is None or m["method"] not in methods or not recorder.done(p):
            continue
        if json.loads((p / "meta.json").read_text()).get("stopped") is None:
            out.append(p.name)
    return out


def rounds(scores: list[Score], method: str) -> list[list[Score]]:
    """A method's rounds, in the sessions' order: each session's r1, r2, ... as listed."""
    out: dict[tuple[str, str], list[Score]] = {}
    for s in scores:
        if s.method == method:
            out.setdefault((s.session, s.trial.rsplit("_r", 1)[1]), []).append(s)
    return list(out.values())


def per_target(scores: list[Score], method: str) -> dict[str, float]:
    """Each target's OptiTrack distance, its rounds averaged (targets OptiTrack never scored left out)."""
    by: dict[str, list[float]] = {}
    for s in scores:
        if s.method == method and np.isfinite(s.real_mm):
            by.setdefault(s.run, []).append(s.real_mm)
    return {r: float(np.mean(v)) for r, v in sorted(by.items())}


def wilcoxon_exact(a, b) -> float:
    """The two-sided exact Wilcoxon signed-rank p of paired samples (zero differences dropped, ties ranked by their
    mean): the share of the 2^n sign patterns whose rank sum is at least as far from its mean as the one seen."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0
    order = np.argsort(np.abs(d))
    ranks = np.empty(n)
    ranks[order] = np.arange(1, n + 1)
    for v in np.unique(np.abs(d)):   # ties: the mean of their ranks
        tied = np.abs(d) == v
        ranks[tied] = ranks[tied].mean()
    seen = abs(ranks[d > 0].sum() - ranks.sum() / 2)
    hits = sum(abs(sum(r for r, s in zip(ranks, signs, strict=True) if s) - ranks.sum() / 2) >= seen - 1e-9
               for signs in itertools.product((False, True), repeat=n))
    return hits / 2 ** n


@dataclass
class Comparison:
    a: str
    b: str
    targets: list[str]
    a_better: int
    mean_a_mm: float
    mean_b_mm: float
    p: float


def compare(scores: list[Score], a: str, b: str) -> Comparison:
    """Method a against method b, target by target (`per_target`), on the targets both have."""
    ta, tb = per_target(scores, a), per_target(scores, b)
    common = [r for r in ta if r in tb]
    x, y = np.array([ta[r] for r in common]), np.array([tb[r] for r in common])
    return Comparison(a, b, common, int((x < y).sum()), float(x.mean()), float(y.mean()), wilcoxon_exact(x, y))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sessions", nargs="+", default=list(SESSIONS), help="session folders under data/")
    ap.add_argument("--registration", type=Path, help="default: the newest in runs/mocap")
    ap.add_argument("--json", type=Path, help="write every score and comparison here")
    args = ap.parse_args(argv)
    scorer = Scorer(args.registration)
    print(f"registration: {scorer.registration}")
    scores = []
    for name in args.sessions:
        session = recorder.data_root() / name
        scores += [scorer.score(session, t) for t in scored_trials(session)]
    print("\nSettled tip distance from the target, mm (median over the test targets); the tip's spread, mm")
    print(f"{'method':14s} {'session':15s} {'round':>5s} {'runs':>4s} {'encoders':>8s} {'OptiTrack':>9s} "
          f"{'spread':>6s}")
    for method in METHODS:
        for rnd in rounds(scores, method):
            real = [s.real_mm for s in rnd if np.isfinite(s.real_mm)]
            spread = [s.spread_mm for s in rnd if np.isfinite(s.spread_mm)]
            print(f"{method:14s} {rnd[0].session:15s} {rnd[0].trial.rsplit('_r', 1)[1]:>5s} {len(rnd):4d} "
                  f"{np.median([s.enc_mm for s in rnd]):8.1f} {np.median(real):9.1f} {np.median(spread):6.1f}")
    print("\nPer target, rounds averaged (OptiTrack, mm)")
    table = {m: per_target(scores, m) for m in METHODS}
    runs = sorted({r for t in table.values() for r in t})
    print(f"{'target':8s} " + " ".join(f"{m:>14s}" for m in METHODS))
    for r in runs:
        print(f"{r:8s} " + " ".join(f"{table[m].get(r, float('nan')):14.1f}" for m in METHODS))
    pairs = [("nominal_delta", "nominal"), ("nominal_delta", "dr"), ("dr_delta", "dr"), ("dr_delta", "nominal"),
             ("dr", "nominal"), ("nominal_delta", "dr_delta")]
    comparisons = [compare(scores, a, b) for a, b in pairs]
    print("\nCompared per target (Wilcoxon signed-rank, two-sided, exact)")
    for c in comparisons:
        print(f"{c.a:14s} vs {c.b:14s} {len(c.targets)} targets, closer on {c.a_better}, mean {c.mean_a_mm:5.1f} vs "
              f"{c.mean_b_mm:5.1f} mm, p = {c.p:.3f}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"registration": str(scorer.registration),
                                         "scores": [asdict(s) for s in scores],
                                         "comparisons": [asdict(c) for c in comparisons]}, indent=1) + "\n")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
