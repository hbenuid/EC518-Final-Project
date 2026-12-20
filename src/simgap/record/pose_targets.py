"""P3: the pose reach's targets on the real arm, split into training and test (docs/project-log.md P3, docs/experiments.md E2).

    uv run python -m simgap.record.pose_targets          # writes configs/pose_targets.toml
    uv run python -m simgap.record.pose_targets --more 45 --seed 2 \
        --check-with runs/posedash_v4b_dr_s0/model_799.pt     # appends 45 training targets to it

Our choices (Dec 8):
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

- **More training targets** (our call, Dec 8, before any run on the arm): `--more N` appends N training targets
  to the file, leaving every target in it as it is, so two rounds of "all train" give the delta model about 150
  clips (ASAP's ~100 for 4 joints, scaled to 6). They are fresh draws (another seed) under the same rules, none
  within MIN_GAP of a test target, picked where the training targets already there leave the space empty (k-means
  with those as fixed centres), PER_RUN to a run after the last run there. With `--check-with` a policy, every
  training run is chained in sim as the window's "all train" runs it, and a new target whose run fails its check is
  swapped for the nearest spare candidate.

A tip pose's distance counts orientation at `tasks.POSE_SCALE` (10 cm per rad), the task's own scale. The file is
fixed before any policy run is recorded (AGENTS.md "Data"): regenerating it changes the split, so don't, once a run
used it. Appending training targets leaves the split of those already there as it was, and the test targets alone
are scored.
"""

from __future__ import annotations

import argparse
import math
import textwrap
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
N_MORE = 45        # training targets appended Dec 8 (`more`), so the file holds N_TRAIN + N_MORE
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


def spread(x: np.ndarray, k: int, rng: np.random.Generator, iters: int = 100,
           fixed: np.ndarray | None = None) -> list[int]:
    """k rows of `x` that cover it evenly: k-means (k-means++ start), then the row nearest each centre. `fixed`:
    centres that are there already and never move (targets picked before), so the k new ones fill what they leave."""
    fixed = np.zeros((0, x.shape[1])) if fixed is None else np.asarray(fixed)
    centres = list(fixed) if len(fixed) else [x[rng.integers(len(x))]]
    while len(centres) < len(fixed) + k:
        d2 = np.min([((x - c) ** 2).sum(1) for c in centres], axis=0)
        centres.append(x[rng.choice(len(x), p=d2 / d2.sum())])
    c = np.array(centres)
    m = len(fixed)
    for _ in range(iters):
        label = np.argmin(((x[:, None] - c[None]) ** 2).sum(-1), axis=1)
        new = np.array([c[i] if i < m or not (label == i).any() else x[label == i].mean(0) for i in range(len(c))])
        if np.allclose(new, c):
            break
        c = new
    picked: list[int] = []
    for centre in c[m:]:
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


def more(n: int, path: Path = OUT, seed: int = 2, candidates: int = CANDIDATES,
         check_with: Path | None = None) -> tuple[list[P.Target], dict]:
    """n more training targets for the file at `path`: fresh draws (`seed`, not the file's), clear with slack, none
    within MIN_GAP of its test targets, spread where its training targets leave room, PER_RUN to a run after its last
    run, named after its last training target. With `check_with` (a policy checkpoint), every training run is then
    chained in sim as the window's "all train" runs it, and a new target whose run fails its check is swapped for the
    spare candidate nearest it (`passable`)."""
    from robotic_arm.settings import load

    settings = load()
    have = P.load_targets(path)
    test = np.array([t.q for t in have if t.split == "test"])
    train = [t for t in have if t.split == "train"]
    poses, _, _ = tasks.pose_dash_bank(candidates, seed)
    ok = clear_with_slack(poses, settings)
    poses = poses[ok]
    kin = P.Kinematics()
    x = features(kin, poses)
    gap = np.min([np.linalg.norm(x - f, axis=1) for f in features(kin, test)], axis=0)
    rest = np.flatnonzero(gap >= MIN_GAP)
    if len(rest) < n:
        raise ValueError(f"only {len(rest)} candidates are clear and {MIN_GAP * 100:g} cm from every test target")
    rng = np.random.default_rng(seed)
    picked = [int(rest[i]) for i in spread(x[rest], n, rng, fixed=features(kin, np.array([t.q for t in train])))]
    first_run = max(int(t.run.split("-")[1]) for t in train) + 1
    first_name = max(int(t.name.split("-")[1]) for t in train) + 1
    order = rng.permutation(n)
    targets = [kin.target(f"train-{first_name + k:02d}", poses[picked[i]], HOLD_S, "train",
                          f"train-{first_run + k // PER_RUN}") for k, i in enumerate(order)]
    swapped: list[str] = []
    if check_with is not None:
        spares = [int(i) for i in rest if int(i) not in picked]
        targets, swapped, picked = passable(train, targets, picked, spares, poses, x, check_with)
    old = features(kin, np.array([t.q for t in train]))
    stats = {"seed": seed, "candidates": candidates, "clear_with_slack": int(ok.sum()),
             "closest_to_test_m": float(np.min(gap[picked])),
             "closest_to_old_train_m": float(np.min([np.linalg.norm(old - x[i], axis=1).min() for i in picked])),
             "checked_with": None if check_with is None else str(check_with), "swapped": swapped}
    return targets, stats


def _failing(check: P.PreviewCheck, targets: list[P.Target]) -> str:
    """The target a failed check names first; a way back that fails counts against the run's last target."""
    names = {t.name for t in targets}
    for p in check.problems:
        if "(" in p and (name := p.split("(")[1].split(")")[0]) in names:
            return name
    return targets[-1].name


def passable(train: list[P.Target], new: list[P.Target], picked: list[int], spares: list[int], poses: np.ndarray,
             x: np.ndarray, checkpoint: Path, say=print) -> tuple[list[P.Target], list[str], list[int]]:
    """Chain every training run, the file's then the new, as the window's "all train" runs them: from the preset,
    each from where the one before ends, the load capped from the preset, a way back to the preset from each end
    (`policy.plan`), with the policy at `checkpoint`. A new target whose run fails is swapped for the spare candidate
    nearest it (same name, same run) and the run checked again; a run of the file's that fails stops it. Returns the
    new targets, what was swapped, and the candidates they now are."""
    from robotic_arm.settings import load

    from simgap.record import safety

    settings = load()
    checker = safety.Checker(e1.sessions_for(), moving=P.JOINTS)
    policy = P.Policy(checkpoint)
    kin = P.Kinematics()
    preset = dict.fromkeys(P.JOINTS, 0.0)
    new, picked, spares, swapped = list(new), list(picked), list(spares), []
    runs = list(dict.fromkeys(t.run for t in [*train, *new]))
    start = preset
    for run in runs:
        while True:
            targets = [t for t in [*train, *new] if t.run == run]
            prev, check = P.plan(policy, targets, start, settings, checker, True, back_to=preset, load_from=preset)
            if check.ok:
                say(f"  {run}: passes")
                break
            bad = _failing(check, targets)
            k = next((k for k, t in enumerate(new) if t.name == bad), None)
            if k is None:
                raise ValueError(f"{run} fails at {bad}, a target already in the file: " + "; ".join(check.problems[:2]))
            if not spares:
                raise ValueError(f"no spare candidate left to swap for {bad}")
            near = min(spares, key=lambda i: float(np.linalg.norm(x[i] - x[picked[k]])))
            spares.remove(near)
            say(f"  {run}: fails at {bad} ({check.problems[0].strip()[:80]}), swapped for a spare "
                f"{np.linalg.norm(x[near] - x[picked[k]]) * 100:.0f} cm from it")
            picked[k] = near
            new[k] = kin.target(bad, poses[near], HOLD_S, "train", run)
            swapped.append(bad)
        start = P.to_arm(settings, prev.q[-1])
    return new, swapped, picked


def append(targets: list[P.Target], stats: dict, path: Path = OUT) -> None:
    """The targets after those in the file, under a note of how they were made; nothing above them changes."""
    from robotic_arm.settings import load

    settings = load()
    runs = sorted({t.run for t in targets}, key=lambda r: int(r.split("-")[1]))
    check = f" --check-with {stats['checked_with']}" if stats.get("checked_with") else ""
    head = (f"{len(targets)} more training targets ({runs[0]} to {runs[-1]}), appended Dec 8 before any run on the "
            "arm (our call, so two rounds of all train give the delta model about 150 clips), by `uv run "
            f"python -m simgap.record.pose_targets --more {len(targets)} --seed {stats['seed']}{check}`: fresh draws, "
            "clear "
            f"with 10 deg slack ({stats['clear_with_slack']} of {stats['candidates']}), every one at least "
            f"{stats['closest_to_test_m'] * 100:.0f} cm from every test target and "
            f"{stats['closest_to_old_train_m'] * 100:.0f} cm from the training targets above (orientation at 10 cm per "
            "rad), spread where those leave room."
            + ("" if not stats.get("checked_with") else
               f" Every training run, chained as all train runs them, passes its check with {stats['checked_with']}; "
               + (f"{', '.join(stats['swapped'])} swapped for the spare nearest, after failing it." if stats["swapped"]
                  else "none was swapped.")))
    lines = ["", "", *("# " + line for line in textwrap.wrap(head, 114))]
    for t in targets:
        lines += _entry(t, settings)
    with path.open("a") as f:
        f.write("\n".join(lines) + "\n")


def _entry(t: P.Target, settings) -> list[str]:
    if t.q is None:
        raise ValueError(f"{t.name} was not made from a pose: every target here is (q)")
    deg = P.to_arm(settings, t.q)
    return ["", "[[target]]", f'name = "{t.name}"', f'split = "{t.split}"', f'run = "{t.run}"',
            "q = [" + ", ".join(f"{v:.6f}" for v in t.q) + "]",
            "# arm deg " + ", ".join(f"{d:.1f}" for d in deg.values())
            + f"; tip at ({', '.join(f'{v * 100:.1f}' for v in t.pos)}) cm"]


def write(targets: list[P.Target], stats: dict, path: Path = OUT, seed: int = SEED) -> None:
    from robotic_arm.settings import load

    settings = load()
    lines = [
        "# P3: the pose reach's targets on the real arm (docs/project-log.md P3, docs/experiments.md E2), split before any policy",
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
        lines += _entry(t, settings)
    path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--candidates", type=int, default=CANDIDATES)
    parser.add_argument("--more", type=int, help="append this many training targets to --out (use another --seed)")
    parser.add_argument("--check-with", type=Path,
                        help="with --more: a policy checkpoint; swap new targets until every training run passes, chained")
    args = parser.parse_args(argv)
    if args.more:
        if args.seed == SEED:
            raise SystemExit(f"--more draws fresh candidates: pass a --seed other than the file's ({SEED})")
        targets, stats = more(args.more, args.out, args.seed, args.candidates, args.check_with)
        append(targets, stats, args.out)
        print(f"appended {len(targets)} training targets to {args.out}: {stats}")
        return
    targets, stats = make(args.seed, args.candidates)
    write(targets, stats, args.out, args.seed)
    print(f"wrote {len(targets)} targets to {args.out}: {stats}")
    ends = [math.dist(t.pos, (0, 0, 0)) for t in targets]
    print(f"tip reach {min(ends) * 100:.0f}-{max(ends) * 100:.0f} cm from the base")


if __name__ == "__main__":
    main()
