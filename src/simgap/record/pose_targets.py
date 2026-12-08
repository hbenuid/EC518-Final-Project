"""P3: the pose reach's targets on the real arm, split into training and test (PLAN.md P3, docs/experiments.md E2).

    uv run python -m simgap.record.pose_targets          # writes configs/pose_targets.toml

The user's choices (Dec 8):
- **10 test targets and 30 training targets**, disjoint. The delta models (M2, M3) fit only on the training runs;
  every method is scored only on the test targets.
- **Spread over the whole safe range.** Candidates are fresh draws of ArmReachPoseDash's own target rule
  (`tasks.pose_dash_bank` with seed SEED, not the env's 0): inside `tasks.dash_bounds`, holdable, 5 cm off the table
  and 1 cm between parts. Each is also checked as a route's pose is, the driven joints 10 deg either side
  (`policy.check_preview`'s rule), since the arm will stand there. The test targets are the candidates nearest the
  centres of N_TEST clusters of the candidates' tip poses, so they cover the space evenly without favouring its
  edges; the training targets likewise from those left, none within MIN_GAP of a test target.
- **Runs.** Each test target is a run of its own (`test-01` ...), started from the preset and ending back there, so
  every method is scored from the same start. The training targets go PER_RUN to a run (`train-1` ...), in a seeded
  random order, so the arm makes varied moves for the delta models.

A tip pose's distance counts orientation at `tasks.POSE_SCALE` (10 cm per rad), the task's own scale. The file is
fixed before any policy run is recorded (AGENTS.md "Data"): regenerating it changes the split, so don't, once a run
used it.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from simgap.record import e1
from simgap.record import policy as P
from simgap.sim import tasks

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "configs" / "pose_targets.toml"
SEED = 1            # the candidates' draw (the env's bank is seed 0)
CANDIDATES = 400    # holdable, clear draws to pick from: about a minute to build
N_TEST, N_TRAIN, PER_RUN = 10, 30, 5
MIN_GAP = 0.05      # m (orientation at 10 cm per rad): no training target this close to a test target
HOLD_S = P.HOLD_S


def features(kin: P.Kinematics, poses: np.ndarray) -> np.ndarray:
    """Each pose's tip, as position (m) and its two frame axes scaled by POSE_SCALE (9): distances in metres."""
    out = []
    for q in poses:
        pos, mat = kin.tip(q)
        r = mat.reshape(3, 3)
        out.append(np.concatenate([pos, tasks.POSE_SCALE * r[:, 0], tasks.POSE_SCALE * r[:, 1]]))
    return np.array(out)


def spread(x: np.ndarray, k: int, rng: np.random.Generator, iters: int = 100) -> list[int]:
    """k rows of `x` that cover it evenly: k-means (k-means++ start), then the row nearest each centre."""
    centres = [x[rng.integers(len(x))]]
    for _ in range(k - 1):
        d2 = np.min([((x - c) ** 2).sum(1) for c in centres], axis=0)
        centres.append(x[rng.choice(len(x), p=d2 / d2.sum())])
    c = np.array(centres)
    for _ in range(iters):
        label = np.argmin(((x[:, None] - c[None]) ** 2).sum(-1), axis=1)
        new = np.array([x[label == i].mean(0) if (label == i).any() else c[i] for i in range(k)])
        if np.allclose(new, c):
            break
        c = new
    picked: list[int] = []
    for centre in c:
        order = np.argsort(((x - centre) ** 2).sum(1))
        picked.append(int(next(i for i in order if i not in picked)))
    return picked


def clear_with_slack(poses: np.ndarray, settings) -> np.ndarray:
    """Which poses stay 5 cm off the table and 1 cm between parts with the driven joints 10 deg either side, as the
    loop's preview check measures (in its worker processes)."""
    pool = P._pool(e1.sessions_for())
    results = list(pool.map(P._clearance, [P.to_arm(settings, q) for q in poses]))
    return np.array([problem is None for problem, _ in results])


def make(seed: int = SEED, candidates: int = CANDIDATES) -> tuple[list[P.Target], dict]:
    """The split: test targets first (one run each), then the training ones (PER_RUN to a run). And what it saw."""
    from robotic_arm.settings import load

    settings = load()
    poses, _, _ = tasks.pose_dash_bank(candidates, seed)
    ok = clear_with_slack(poses, settings)
    poses = poses[ok]
    kin = P.Kinematics()
    x = features(kin, poses)
    rng = np.random.default_rng(seed)
    test = spread(x, N_TEST, rng)
    gap = np.min([np.linalg.norm(x - x[i], axis=1) for i in test], axis=0)
    rest = np.flatnonzero(gap >= MIN_GAP)
    train = [int(rest[i]) for i in spread(x[rest], N_TRAIN, rng)]
    order = rng.permutation(len(train))
    targets = [kin.target(f"test-{i + 1:02d}", poses[j], HOLD_S, "test", f"test-{i + 1:02d}")
               for i, j in enumerate(test)]
    targets += [kin.target(f"train-{k + 1:02d}", poses[train[i]], HOLD_S, "train", f"train-{k // PER_RUN + 1}")
                for k, i in enumerate(order)]
    stats = {"candidates": candidates, "clear_with_slack": int(ok.sum()),
             "closest_train_to_test_m": float(np.min([gap[train]])),
             "test_spacing_m": float(np.min([np.linalg.norm(x[a] - x[b]) for a in test for b in test if a < b]))}
    return targets, stats


def write(targets: list[P.Target], stats: dict, path: Path = OUT, seed: int = SEED) -> None:
    from robotic_arm.settings import load

    settings = load()
    lines = [
        "# P3: the pose reach's targets on the real arm (PLAN.md P3, docs/experiments.md E2), split before any policy",
        f"# run is recorded. Written by `uv run python -m simgap.record.pose_targets` (seed {seed}); never by hand, and",
        "# never regenerated once a run has used it. Each target is a pose of the policy's joints in URDF radians",
        "# (base_yaw, shoulder_pitch, elbow_pitch, forearm_roll, wrist_pitch, wrist_roll); its tip pose is computed from",
        "# it. The comment under each gives the arm's degrees (the dashboard's) and the tip, for reading only.",
        (f"# {stats['candidates']} candidates, {stats['clear_with_slack']} clear with 10 deg slack; test targets at least "
        f"{stats['test_spacing_m'] * 100:.0f} cm apart, every"),
        (f"# training target at least {stats['closest_train_to_test_m'] * 100:.0f} cm from every test target (orientation "
        "at 10 cm per rad)."),
        "",
        f"hold_s = {HOLD_S}",
    ]
    for t in targets:
        if t.q is None:
            raise ValueError(f"{t.name} was not made from a pose: every target here is (q)")
        deg = P.to_arm(settings, t.q)
        lines += ["", "[[target]]", f'name = "{t.name}"', f'split = "{t.split}"', f'run = "{t.run}"',
                  "q = [" + ", ".join(f"{v:.6f}" for v in t.q) + "]",
                  "# arm deg " + ", ".join(f"{d:.1f}" for d in deg.values())
                  + f"; tip at ({', '.join(f'{v * 100:.1f}' for v in t.pos)}) cm"]
    path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--candidates", type=int, default=CANDIDATES)
    args = parser.parse_args(argv)
    targets, stats = make(args.seed, args.candidates)
    write(targets, stats, args.out, args.seed)
    print(f"wrote {len(targets)} targets to {args.out}: {stats}")
    ends = [math.dist(t.pos, (0, 0, 0)) for t in targets]
    print(f"tip reach {min(ends) * 100:.0f}-{max(ends) * 100:.0f} cm from the base")


if __name__ == "__main__":
    main()
