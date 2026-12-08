"""E1's command set (configs/e1.toml, docs/experiments.md) as trajectories: when each 0xF5 target goes out, from
where, and how long to record.

Angles are the arm's own degrees. A trajectory never moves the joint from where it stands at t = 0 without a command:
the recorder first brings the joint to `start_deg` and waits for it to settle, then records `duration_s`, sending
`targets_deg[i]` at `times_s[i]`. Streamed trajectories (sinusoids, chirps) send a target every 1 / rate_hz, as the
policies do in sim; steps send one target per step and let the driver's ramp do the rest.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CONFIG = Path(__file__).resolve().parents[3] / "configs" / "e1.toml"
CAP_SHARE = 0.9   # streamed train trajectories stay at this share of the speed and acceleration caps


@dataclass(frozen=True)
class Trajectory:
    name: str                    # the trial name's trajectory part: "steps-s0", "sin20-2.5", "chirp", "sweep" ...
    kind: str                    # step | sine | chirp | sync | rest | sweep
    split: str                   # train | test | session (sync, rest, sweep: no split, never fitted on)
    joint: str
    start_deg: float | None      # where the joint is brought before recording; None: left where it is (rest)
    times_s: np.ndarray          # when each target goes out, from the start of recording
    targets_deg: np.ndarray
    duration_s: float
    speed_dps: float | None = None   # the moves' speed; None: the session cap
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        if len(self.times_s) != len(self.targets_deg):
            raise ValueError(f"{self.name}: {len(self.times_s)} times for {len(self.targets_deg)} targets")
        if len(self.times_s) and (np.any(np.diff(self.times_s) <= 0) or self.times_s[-1] > self.duration_s):
            raise ValueError(f"{self.name}: command times must rise and end inside the recording")

    def extent(self) -> tuple[float, float]:
        """The lowest and highest angle the trajectory sends the joint to, its start included."""
        values = list(self.targets_deg) + ([] if self.start_deg is None else [self.start_deg])
        return (min(values), max(values)) if values else (math.inf, -math.inf)


def load(path: Path = CONFIG) -> dict:
    with path.open("rb") as f:
        return tomllib.load(f)


def steps(joint: str, start: float, sizes: list[float], hold_s: float, settle_s: float, split: str,
          name: str, speed: float, accel: float) -> Trajectory:
    """From `start`: up by each size and back, then down by it and back. Each command is held for the move's own
    time at `speed` and `accel` (the driver's ramp), plus `hold_s` at rest."""
    times, targets = [], []
    t = settle_s
    for size in sizes:
        for sign in (1.0, -1.0):
            for target in (start + sign * size, start):
                times.append(t)
                targets.append(target)
                t += move_time(size, speed, accel) + hold_s
    return Trajectory(name, "step", split, joint, start, np.array(times), np.array(targets), t + settle_s,
                      params={"sizes_deg": list(sizes), "hold_s": hold_s})


def sine(joint: str, centre: float, amplitude: float, period: float, duration: float, rate_hz: float,
         settle_s: float, split: str) -> Trajectory:
    """centre + amplitude * sin(2 pi t / period), streamed at rate_hz for `duration`, then back to centre."""
    t = np.arange(0.0, duration, 1.0 / rate_hz)
    targets = centre + amplitude * np.sin(2 * np.pi * t / period)
    times = np.append(t, duration) + settle_s
    targets = np.append(targets, centre)
    return Trajectory(f"sin{amplitude:g}-{period:g}", "sine", split, joint, centre, times, targets,
                      duration + 2 * settle_s,
                      params={"amplitude_deg": amplitude, "period_s": period, "duration_s": duration,
                              "rate_hz": rate_hz})


def chirp(joint: str, centre: float, f0: float, f1: float, amplitude: float, duration: float, rate_hz: float,
          speed_cap: float, accel_cap: float, settle_s: float) -> Trajectory:
    """A linear chirp from f0 to f1 Hz whose amplitude shrinks with frequency to stay at CAP_SHARE of the caps. The
    shrinking adds speed and acceleration of its own, so the whole chirp is then scaled from its peaks as the driver
    gets them: the targets' differences at rate_hz."""

    def shape(t: np.ndarray) -> np.ndarray:
        f = f0 + (f1 - f0) * t / duration
        phase = 2 * np.pi * (f0 * t + (f1 - f0) * t**2 / (2 * duration))
        w = 2 * np.pi * f
        amp = np.minimum.reduce([np.full_like(t, amplitude), CAP_SHARE * speed_cap / w, CAP_SHARE * accel_cap / w**2])
        return amp * np.sin(phase)

    t = np.arange(0.0, duration, 1.0 / rate_hz)
    x = shape(t)
    v = np.abs(np.diff(x)).max() * rate_hz
    a = np.abs(np.diff(x, 2)).max() * rate_hz**2
    scale = min(1.0, CAP_SHARE * speed_cap / v, CAP_SHARE * accel_cap / a)
    targets = centre + scale * x
    times = np.append(t, duration) + settle_s
    return Trajectory("chirp", "chirp", "train", joint, centre, times, np.append(targets, centre),
                      duration + 2 * settle_s,
                      params={"f0_hz": f0, "f1_hz": f1, "amplitude_deg": amplitude, "duration_s": duration,
                              "rate_hz": rate_hz, "scale": round(float(scale), 4)})


def sync(joint: str, start: float, step_deg: float, hold_s: float, settle_s: float) -> Trajectory:
    """docs/data.md's sync move: a step and back, as sharp as the joint's ramp allows."""
    return Trajectory("sync", "sync", "session", joint, start, np.array([settle_s, settle_s + hold_s]),
                      np.array([start + step_deg, start]), settle_s + 2 * hold_s + settle_s,
                      params={"step_deg": step_deg, "hold_s": hold_s})


def rest(joint: str, duration: float) -> Trajectory:
    """docs/mocap.md's noise floor: nothing sent, everything still."""
    return Trajectory("rest", "rest", "session", joint, None, np.array([]), np.array([]), duration,
                      params={"duration_s": duration})


def move_time(distance: float, speed: float, accel: float) -> float:
    """How long a trapezoidal (or triangular) move of `distance` takes at `speed` and `accel`."""
    d = abs(distance)
    if d * accel <= speed**2:
        return 2 * math.sqrt(d / accel)
    return d / speed + speed / accel


def sweep(joint: str, start: float, lo: float, hi: float, speed: float, accel: float, settle_s: float) -> Trajectory:
    """docs/mocap.md's axis fit: from `start` to `hi`, to `lo`, and back to `start`, slowly."""
    times, targets, t, at = [], [], settle_s, start
    for target in (hi, lo, start):
        times.append(t)
        targets.append(target)
        t += move_time(target - at, speed, accel) + 0.5
        at = target
    return Trajectory("sweep", "sweep", "session", joint, start, np.array(times), np.array(targets), t + settle_s,
                      speed_dps=speed, params={"range_deg": [lo, hi], "speed_dps": speed})


def too_fast(amplitude: float, period: float, speed_cap: float, accel_cap: float) -> bool:
    """Whether a sinusoid's peak speed (2 pi A / T) or acceleration (4 pi^2 A / T^2) passes CAP_SHARE of a cap."""
    return (2 * math.pi * amplitude / period > CAP_SHARE * speed_cap
            or 4 * math.pi**2 * amplitude / period**2 > CAP_SHARE * accel_cap)


def sine_grid(cfg: dict, speed_cap: float, accel_cap: float) -> list[tuple[float, float]]:
    """sine_train's (amplitude, period) pairs: the grid minus the test pair and minus any pair past CAP_SHARE of a
    cap (peak speed 2 pi A / T, peak acceleration 4 pi^2 A / T^2)."""
    test = (cfg["sine_test"]["amplitude_deg"], cfg["sine_test"]["period_s"])
    pairs = []
    for a in cfg["sine_train"]["amplitudes_deg"]:
        for p in cfg["sine_train"]["periods_s"]:
            if (a, p) != test and not too_fast(a, p, speed_cap, accel_cap):
                pairs.append((a, p))
    return pairs


@dataclass(frozen=True)
class Motion:
    """Several joints at once (E1's all-joints set): at `times_s[i]`, each of `joints` is sent its column of
    `targets_deg[i]`. Every target lies inside `box`, which simgap.record.safety checks whole."""

    name: str                    # "hops-s1", "wander-s2"
    kind: str                    # hops | wander
    split: str
    joints: tuple[str, ...]
    start: dict[str, float]      # where the joints are brought before recording, and where they end
    times_s: np.ndarray
    targets_deg: np.ndarray      # (len(times_s), len(joints))
    duration_s: float
    box: dict[str, tuple[float, float]]
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.targets_deg.shape != (len(self.times_s), len(self.joints)):
            raise ValueError(f"{self.name}: targets {self.targets_deg.shape} for {len(self.times_s)} times and "
                             f"{len(self.joints)} joints")
        if len(self.times_s) and (np.any(np.diff(self.times_s) <= 0) or self.times_s[-1] > self.duration_s):
            raise ValueError(f"{self.name}: command times must rise and end inside the recording")
        for k, j in enumerate(self.joints):
            lo, hi = self.box[j]
            if not (lo - 1e-9 <= self.targets_deg[:, k].min() and self.targets_deg[:, k].max() <= hi + 1e-9
                    and lo <= self.start[j] <= hi):
                raise ValueError(f"{self.name}: {j} leaves its box {self.box[j]}")


def hops(seed: int, box: dict[str, tuple[float, float]], count: int, speed: dict[str, float],
         accel: dict[str, float], hold_s: float, settle_s: float, split: str) -> Motion:
    """`count` random poses in `box` (seeded), every joint sent to each at once, held `hold_s` after the slowest one
    arrives (its move time at its speed and ramp), then back to the box's centre."""
    joints = tuple(box)
    rng = np.random.default_rng(seed)
    centre = np.array([(box[j][0] + box[j][1]) / 2 for j in joints])
    poses = np.round(np.column_stack([rng.uniform(*box[j], size=count) for j in joints]), 1)
    times, targets, t, at = [], [], settle_s, centre
    for pose in [*poses, centre]:
        times.append(t)
        targets.append(pose)
        t += max(move_time(pose[k] - at[k], speed[j], accel[j]) for k, j in enumerate(joints)) + hold_s
        at = pose
    return Motion(f"hops-s{seed}", "hops", split, joints, dict(zip(joints, centre.tolist(), strict=True)),
                  np.array(times), np.array(targets), t + settle_s - hold_s, dict(box),
                  params={"seed": seed, "count": count, "hold_s": hold_s})


def wander(seed: int, box: dict[str, tuple[float, float]], duration: float, f_hz: tuple[float, float],
           rate_hz: float, speed: dict[str, float], accel: dict[str, float], settle_s: float, split: str,
           taper_s: float = 5.0) -> Motion:
    """Every joint at once along its own smooth random path about the box's centre, streamed at rate_hz: a sum of
    three sines at random frequencies in `f_hz` and random phases (seeded), eased in and out over `taper_s`, scaled
    to stay inside the box and at CAP_SHARE of each joint's speed and ramp."""
    joints = tuple(box)
    rng = np.random.default_rng(seed)
    fine = np.arange(0.0, duration + 1e-9, 0.002)
    taper = np.clip(np.minimum(fine, duration - fine) / taper_s, 0.0, 1.0)
    env = 0.5 - 0.5 * np.cos(np.pi * taper)
    t = np.arange(0.0, duration, 1.0 / rate_hz)
    cols, amps = [], {}
    for j in joints:
        f = rng.uniform(*f_hz, size=3)
        phase = rng.uniform(0, 2 * np.pi, size=3)
        w = rng.uniform(0.5, 1.0, size=3)
        w /= w.sum()

        def unit(x, f=f, phase=phase, w=w):
            return sum(wi * (np.sin(2 * np.pi * fi * x + p) - np.sin(p)) for wi, fi, p in zip(w, f, phase, strict=True))

        shape = env * unit(fine)
        shape /= max(np.abs(shape).max(), 1e-9)
        v = np.abs(np.gradient(shape, 0.002)).max()
        a = np.abs(np.gradient(np.gradient(shape, 0.002), 0.002)).max()
        half = (box[j][1] - box[j][0]) / 2
        amp = min(half, CAP_SHARE * speed[j] / v, CAP_SHARE * accel[j] / a)
        amps[j] = round(float(amp), 2)
        centre = (box[j][0] + box[j][1]) / 2
        cols.append(centre + amp * np.interp(t, fine, shape))
    targets = np.column_stack(cols)
    centre = np.array([(box[j][0] + box[j][1]) / 2 for j in joints])
    times = np.append(t, duration) + settle_s
    targets = np.vstack([targets, centre])
    return Motion(f"wander-s{seed}", "wander", split, joints, dict(zip(joints, centre.tolist(), strict=True)), times,
                  targets, duration + 2 * settle_s, dict(box),
                  params={"seed": seed, "duration_s": duration, "f_hz": list(f_hz), "amplitude_deg": amps,
                          "rate_hz": rate_hz})


@dataclass(frozen=True)
class Trial:
    """One recording: a trajectory (or a Motion, several joints at once), with the other joints at `hold`, repeat
    `rep`."""

    name: str                      # e1_<joint>[-<hold>]_<trajectory>_r<rep>, e1_all_<motion>_r<rep> (docs/data.md)
    trajectory: Trajectory | Motion
    hold_name: str
    hold: dict[str, float]
    rep: int


def plan(joint: str, speed_cap: float, accel_cap: float, box: tuple[float, float], cfg: dict | None = None,
         hold: str | None = None) -> list[Trial]:
    """Every E1 trial of `joint`, in the order they run: the axis sweep (once per joint, in its first hold), then per
    hold the steps, the test sinusoid, the train sinusoids and the chirp. `hold`: only that hold's trials (the sweep
    belongs to the first hold). The caps are the joint's (the dashboard's speed and ramp): a test sinusoid
    past CAP_SHARE of them is refused, since the joint could not follow it."""
    cfg = load() if cfg is None else cfg
    jc = cfg["joint"][joint]
    te = cfg["sine_test"]
    if too_fast(te["amplitude_deg"], te["period_s"], speed_cap, accel_cap):
        raise ValueError(f"{joint}: the test sinusoid ({te['amplitude_deg']:g} deg, {te['period_s']:g} s) passes "
                         f"{CAP_SHARE:.0%} of its caps ({speed_cap:g} deg/s, {accel_cap:.1f} deg/s^2)")
    rate, settle, repeats = cfg["rate_hz"], cfg["settle_s"], cfg["repeats"]
    trials: list[Trial] = []
    for h, (hold_name, spec) in enumerate(jc["holds"].items()):
        if hold is not None and hold_name != hold:
            continue
        prefix = f"e1_{joint}" if hold_name == "default" else f"e1_{joint}-{hold_name}"
        pose = {k: float(v) for k, v in spec["pose"].items()}
        starts = [float(s) for s in spec["starts_deg"]]
        if len(starts) != 3:
            raise ValueError(f"{joint} {hold_name}: starts_deg needs three angles, got {starts}")
        centre = starts[1]

        def add(traj: Trajectory, rep: int, prefix=prefix, hold_name=hold_name, pose=pose) -> None:
            trials.append(Trial(f"{prefix}_{traj.name}_r{rep}", traj, hold_name, pose, rep))

        if h == 0:
            lo, hi = (float(v) for v in jc["sweep_deg"])
            add(sweep(joint, centre, lo, hi, cfg["sweep"]["speed_dps"], accel_cap, settle), 1)
        st = cfg["steps"]
        for rep in range(1, repeats + 1):
            for k, start in enumerate(starts):
                split = "test" if k == st["test_start"] else "train"
                add(steps(joint, start, st["sizes_deg"], st["hold_s"], settle, split, f"steps-s{k}", speed_cap,
                          accel_cap), rep)
        for rep in range(1, te["runs"] + 1):
            add(sine(joint, centre, te["amplitude_deg"], te["period_s"], te["duration_s"], rate, settle, "test"), rep)
        for a, p in sine_grid(cfg, speed_cap, accel_cap):
            duration = p * math.ceil(cfg["sine_train"]["min_duration_s"] / p)
            for rep in range(1, repeats + 1):
                add(sine(joint, centre, a, p, duration, rate, settle, "train"), rep)
        ch = cfg["chirp"]
        for rep in range(1, repeats + 1):
            add(chirp(joint, centre, ch["f0_hz"], ch["f1_hz"], ch["amplitude_deg"], ch["duration_s"], rate,
                      speed_cap, accel_cap, settle), rep)
    if not trials:
        raise KeyError(f"{joint} has no hold named {hold!r}: {list(jc['holds'])}")
    check(trials, box)
    return trials


def plan_all(speed: dict[str, float], accel: dict[str, float], limits: dict[str, tuple[float, float]],
             cfg: dict | None = None, section: str = "all", kinds: Sequence[str] = ("hops", "wander")) -> list[Trial]:
    """A set of motions that move several joints at once: [all] in configs/e1.toml (the three driven joints) or
    [every] (all six, the wrist included). Per seed, its hops then its wander (or only the `kinds` asked for), each
    `repeats` times. The test seeds are held out. The box must lie inside each joint's limits (the dashboard's
    Min / Max)."""
    cfg = load() if cfg is None else cfg
    al = cfg[section]
    box = {j: (float(lo), float(hi)) for j, (lo, hi) in al["box"].items()}
    for j, (lo, hi) in box.items():
        if not (limits[j][0] <= lo < hi <= limits[j][1]):
            raise ValueError(f"[{section}] box {j} {box[j]} is not inside the limits {limits[j]}")
    trials = []
    for seed in al["seeds"]:
        split = "test" if seed in al["test_seeds"] else "train"
        motions = []
        if "hops" in kinds:
            motions.append(hops(seed, box, al["hops"]["count"], speed, accel, al["hops"]["hold_s"], cfg["settle_s"],
                                split))
        if "wander" in kinds:
            motions.append(wander(seed, box, al["wander"]["duration_s"], tuple(al["wander"]["f_hz"]), cfg["rate_hz"],
                                  speed, accel, cfg["settle_s"], split))
        for motion in motions:
            for rep in range(1, al["repeats"] + 1):
                trials.append(Trial(f"e1_{section}_{motion.name}_r{rep}", motion, section, {}, rep))
    return trials


def check(trials: list[Trial], box: tuple[float, float]) -> None:
    """Every target and start inside the joint's limits (the dashboard's Min / Max), and trial names unique; raises
    ValueError naming the first that is not."""
    seen = set()
    for trial in trials:
        if not isinstance(trial.trajectory, Trajectory):
            raise TypeError(f"{trial.name}: check takes one joint's trajectories, not a Motion")
        lo, hi = trial.trajectory.extent()
        if lo < box[0] or hi > box[1]:
            raise ValueError(f"{trial.name} goes to {lo:.1f}..{hi:.1f} deg, outside the limits {box}")
        if trial.name in seen:
            raise ValueError(f"two trials named {trial.name}")
        seen.add(trial.name)
