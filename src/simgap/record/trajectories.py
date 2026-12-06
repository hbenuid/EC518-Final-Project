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
          name: str) -> Trajectory:
    """From `start`: up by each size and back, then down by it and back, each command held `hold_s`."""
    times, targets = [], []
    t = settle_s
    for size in sizes:
        for sign in (1.0, -1.0):
            for target in (start + sign * size, start):
                times.append(t)
                targets.append(target)
                t += hold_s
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
    """A linear chirp from f0 to f1 Hz whose amplitude shrinks so its peak speed and acceleration stay at CAP_SHARE of
    the caps."""
    t = np.arange(0.0, duration, 1.0 / rate_hz)
    f = f0 + (f1 - f0) * t / duration
    phase = 2 * np.pi * (f0 * t + (f1 - f0) * t**2 / (2 * duration))
    w = 2 * np.pi * f
    amp = np.minimum.reduce([np.full_like(t, amplitude), CAP_SHARE * speed_cap / w, CAP_SHARE * accel_cap / w**2])
    targets = centre + amp * np.sin(phase)
    times = np.append(t, duration) + settle_s
    return Trajectory("chirp", "chirp", "train", joint, centre, times, np.append(targets, centre),
                      duration + 2 * settle_s,
                      params={"f0_hz": f0, "f1_hz": f1, "amplitude_deg": amplitude, "duration_s": duration,
                              "rate_hz": rate_hz})


def sync(joint: str, start: float, step_deg: float, hold_s: float, settle_s: float) -> Trajectory:
    """docs/data.md's sync move: a sharp step and back, at the session caps."""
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


def sine_grid(cfg: dict, speed_cap: float, accel_cap: float) -> list[tuple[float, float]]:
    """sine_train's (amplitude, period) pairs: the grid minus the test pair and minus any pair past CAP_SHARE of a
    cap (peak speed 2 pi A / T, peak acceleration 4 pi^2 A / T^2)."""
    test = (cfg["sine_test"]["amplitude_deg"], cfg["sine_test"]["period_s"])
    pairs = []
    for a in cfg["sine_train"]["amplitudes_deg"]:
        for p in cfg["sine_train"]["periods_s"]:
            fast = 2 * math.pi * a / p > CAP_SHARE * speed_cap or 4 * math.pi**2 * a / p**2 > CAP_SHARE * accel_cap
            if (a, p) != test and not fast:
                pairs.append((a, p))
    return pairs


@dataclass(frozen=True)
class Trial:
    """One recording: a trajectory, with the other joints at `hold`, repeat `rep`."""

    name: str                      # e1_<joint>[-<hold>]_<trajectory>_r<rep> (docs/data.md)
    trajectory: Trajectory
    hold_name: str
    hold: dict[str, float]
    rep: int


def plan(joint: str, speed_cap: float, accel_cap: float, box: tuple[float, float], cfg: dict | None = None,
         hold: str | None = None) -> list[Trial]:
    """Every E1 trial of `joint`, in the order they run: the axis sweep (once per joint, in its first hold), then per
    hold the steps, [3]'s test sinusoid, the train sinusoids and the chirp. `hold`: only that hold's trials (the
    sweep belongs to the first hold)."""
    cfg = load() if cfg is None else cfg
    jc = cfg["joint"][joint]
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
                add(steps(joint, start, st["sizes_deg"], st["hold_s"], settle, split, f"steps-s{k}"), rep)
        te = cfg["sine_test"]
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


def check(trials: list[Trial], box: tuple[float, float]) -> None:
    """Every target and start inside the safe box, and trial names unique; raises ValueError naming the first that
    is not."""
    seen = set()
    for trial in trials:
        lo, hi = trial.trajectory.extent()
        if lo < box[0] or hi > box[1]:
            raise ValueError(f"{trial.name} goes to {lo:.1f}..{hi:.1f} deg, outside the safe box {box}")
        if trial.name in seen:
            raise ValueError(f"two trials named {trial.name}")
        seen.add(trial.name)
