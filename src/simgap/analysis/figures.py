"""Charts of the sim results so far, regenerated from the training runs (AGENTS.md "Data", docs/sim.md).

    uv run python -m simgap.analysis.figures                                  # every chart, into runs/presentation/
    uv run python -m simgap.analysis.figures --only reach_settled tracking --runs runs --out runs/presentation

Inputs: the runs under --runs (TensorBoard events, the job logs copied next to them as `<run>.log`, checkpoints) and
the arm's model. Settled errors come from `simgap.sim.evaluate`, cached in `<out>/settled.json` by task, checkpoint
and its modification time, so a re-run evaluates only new checkpoints. A chart whose runs are missing is skipped
with a note. Charts are 1600 x 900 PNGs for slides, in the dataviz skill's reference palette: blue, orange and aqua,
checked together for colour-vision deficiency on the light surface. Aqua sits under 3:1 contrast there, so where it
marks a point the point is also labelled.
"""

import argparse
import json
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

from simgap.sim import actuator, scene, tasks

if TYPE_CHECKING:
    from mpl_toolkits.mplot3d import Axes3D, axis3d

# The dataviz reference palette (light mode) and its chart chrome.
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, BLUE_100, NEUTRAL = "#2a78d6", "#eb6834", "#1baf7a", "#cde2fb", "#f0efec"
NOMINAL, DR = BLUE, ORANGE
W, H, DPI = 8.0, 4.5, 200  # 1600 x 900 px

# Which runs each chart reads, relative to --runs. Seeds that are missing are left out.
SEEDS = (0, 1, 2)
REACH_CHECKPOINT = "model_1499.pt"
TRACK_JOINTS = {"base_yaw": "Base yaw", "shoulder_pitch": "Shoulder pitch", "elbow_pitch": "Elbow pitch"}
POSE_VERSIONS = {  # name -> (run prefix, checkpoint, colour, label): the three ArmReachPose reward designs
    "v1": ("pose_s", "model_2999.pt", BLUE, "v1: reaches, ignores the angle"),
    "v2": ("pose2_s", "model_2999.pt", ORANGE, "v2: points, ignores the spot"),
    "v3": ("pose3_sym_s", "model_2999.pt", AQUA, "v3: both"),
}
FIXED_LEAD_DEG = 0.56  # tracking baseline: command the reference 100 ms ahead (docs/sim.md, ArmJointTrack)


def _font() -> str:
    names = {f.name for f in font_manager.fontManager.ttflist}
    return next((n for n in ("Noto Sans", "Inter", "DejaVu Sans") if n in names), "sans-serif")


def _style() -> None:
    plt.rcParams.update({
        "font.family": _font(), "font.size": 13, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
        "axes.linewidth": 1.0, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0,
        "grid.linestyle": "-", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    })


# ---- inputs -----------------------------------------------------------------------------------------------------------


def scalars(run: Path, tag: str) -> tuple[np.ndarray, np.ndarray]:
    """A TensorBoard scalar of a run, by the end of its tag ("Metrics/distance"), as (steps, values)."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(run), size_guidance={"scalars": 0})
    ea.Reload()
    name = next(t for t in ea.Tags()["scalars"] if t.endswith(tag) and "weighted" not in t)
    events = ea.Scalars(name)
    return np.array([e.step for e in events]), np.array([e.value for e in events])


def job_gpu(log: str) -> str:
    """The GPU a job ran on, from the `nvidia-smi` line scc/train.qsub prints ("NVIDIA L40S, 610.57.04")."""
    m = re.search(r"^NVIDIA ([^,\n]+), [\d.]+$", log, re.MULTILINE)
    return m.group(1).replace(" 80GB PCIe", "") if m else "?"


def job_minutes(log: str) -> float:
    """A job's wall time, from scc/train.qsub's first line ("... at <date>: ...") and last ("Finished at <date>").
    `date` prints a zone name ("EST") that strptime only knows locally, so it is dropped: both ends share it."""

    def parse(stamp: str) -> datetime:
        day, month, date, clock, *_, year = stamp.split()
        return datetime.strptime(f"{day} {month} {date} {clock} {year}", "%a %b %d %H:%M:%S %Y")

    start = re.search(r"^Job \d+ on \S+ at (.+?): ", log, re.MULTILINE)
    end = re.search(r"^Finished at (.+)$", log, re.MULTILINE)
    if not (start and end):
        raise ValueError("not a complete scc/train.qsub log")
    return (parse(end.group(1)) - parse(start.group(1))).total_seconds() / 60


class Settled:
    """Settled errors from simgap.sim.evaluate, cached on disk by (task, checkpoint, modification time)."""

    def __init__(self, cache: Path):
        self.cache = cache
        self.data = json.loads(cache.read_text()) if cache.exists() else {}

    @staticmethod
    def key(env_id: str, checkpoint: Path) -> str:
        return f"{env_id}|{checkpoint.resolve()}|{checkpoint.stat().st_mtime_ns}"

    def __call__(self, env_id: str, checkpoint: Path) -> dict[str, float]:
        k = self.key(env_id, checkpoint)
        if k not in self.data:
            from simgap.sim import evaluate

            print(f"  evaluating {checkpoint} in {env_id}", flush=True)
            self.data[k] = evaluate.evaluate(env_id, checkpoint).summary()
            self.cache.write_text(json.dumps(self.data, indent=1))
        return self.data[k]


def _runs(root: Path, prefix: str) -> list[Path]:
    return [root / f"{prefix}{s}" for s in SEEDS if (root / f"{prefix}{s}").is_dir()]


def _need(run: Path) -> Path:
    if not run.is_dir():
        raise FileNotFoundError(run.name)
    return run


# ---- drawing ------------------------------------------------------------------------------------------------------------


def _figure(title: str, subtitle: str):
    f, ax = plt.subplots(figsize=(W, H), dpi=DPI)
    f.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.14)
    f.text(0.09, 0.93, title, fontsize=19, fontweight="semibold", color=INK, ha="left")
    f.text(0.09, 0.875, subtitle, fontsize=12.5, color=INK2, ha="left")
    return f, ax


def _header_legend(f, labels=("Trained nominal", "Trained with domain randomization"), colours=(NOMINAL, DR)) -> None:
    """The legend under the subtitle, clear of the marks and their labels."""
    handles = [Rectangle((0, 0), 1, 1, fc=c) for c in colours]
    f.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.082, 0.86), ncols=len(labels), fontsize=12,
             handlelength=1.2)
    f.subplots_adjust(top=0.74)


def _column(ax, x: float, height: float, width: float, colour: str, radius_px: float = 4.0) -> None:
    """A column with a rounded data-end and a square base (dataviz mark spec)."""
    (x0, y0), (x1, y1) = ax.transData.inverted().transform([(0, 0), (1, 1)])
    rx, ry = abs(x1 - x0) * radius_px, abs(y1 - y0) * radius_px
    r = min(rx, width / 2)
    ax.add_patch(FancyBboxPatch((x - width / 2, 0), width, height, boxstyle=f"round,pad=0,rounding_size={r}",
                                mutation_aspect=min(ry, height / 2) / max(r, 1e-12), fc=colour, ec="none", lw=0))
    ax.add_patch(Rectangle((x - width / 2, 0), width, height / 2, fc=colour, ec="none", lw=0))


def _smooth(y: np.ndarray, k: int = 25) -> np.ndarray:
    pad = np.pad(y, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def _save(f, out: Path, name: str) -> None:
    f.savefig(out / name, dpi=DPI)
    plt.close(f)
    print("wrote", out / name, flush=True)


# ---- the charts ---------------------------------------------------------------------------------------------------------


def reach_settled(runs: Path, out: Path, settled: Settled) -> None:
    """ArmReach3's settled error, nominal vs DR policies, in the nominal and in randomized sims."""
    groups = (("ArmReach3", "Nominal sim"), ("ArmReach3-DR", "Randomized sims"))
    kinds = (("reach3_s", NOMINAL), ("reach3_dr_s", DR))
    vals = {(env, prefix): [settled(env, r / REACH_CHECKPOINT)["distance_mm_median"] for r in _runs(runs, prefix)]
            for env, _ in groups for prefix, _ in kinds}
    if not all(vals.values()):
        raise FileNotFoundError("reach3 runs")
    f, ax = _figure("The reach settles within about 6 mm",
                    "Median tip distance after each 5 s target, 3 seeds per policy (dots), in simulation")
    width = 0.17
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 11)
    for gi, (env, _) in enumerate(groups):
        for si, (prefix, colour) in enumerate(kinds):
            x, v = gi + (si - 0.5) * (width + 0.03), vals[(env, prefix)]
            _column(ax, x, float(np.mean(v)), width, colour)
            ax.scatter([x] * len(v), v, s=22, color=SURFACE, edgecolor=INK2, lw=1.0, zorder=3)
            ax.text(x, max(v) + 0.3, f"{np.mean(v):.1f}", ha="center", va="bottom", fontsize=12.5, color=INK)
    ax.set_xticks([0, 1], [g[1] for g in groups], fontsize=13.5, color=INK)
    ax.set_ylabel("settled tip error (mm)")
    ax.grid(axis="x", visible=False)
    _header_legend(f)
    _save(f, out, "chart_reach_settled_error.png")


def reach_learning(runs: Path, out: Path, settled: Settled) -> None:
    """ArmReach3's fine-reach reward over training, nominal vs DR, mean and range over seeds."""
    f, ax = _figure("Learning to reach", "Fine-reach reward per step (2 cm kernel): mean of 3 seeds, band = their range")
    for prefix, colour, label, end in (("reach3_s", NOMINAL, "Nominal", "Nominal"),
                                       ("reach3_dr_s", DR, "Domain randomization", "DR")):
        found = _runs(runs, prefix)
        if not found:
            raise FileNotFoundError(prefix)
        curves = [scalars(r, "reward_step/reach_fine") for r in found]
        n = min(len(y) for _, y in curves)
        steps, ys = curves[0][0][:n], np.array([_smooth(y[:n]) for _, y in curves])
        ax.fill_between(steps, ys.min(0), ys.max(0), color=colour, alpha=0.12, lw=0)
        ax.plot(steps, ys.mean(0), color=colour, lw=2, solid_capstyle="round", label=label)
        ax.text(steps[-1] + 20, ys.mean(0)[-1], end, va="center", fontsize=12, color=INK2)
    ax.set_xlim(0, 1500)
    ax.set_ylim(0, 0.42)
    ax.set_xlabel("training iteration (98k simulated steps each)")
    ax.set_ylabel("reward per step")
    ax.legend(loc="lower right", fontsize=12)
    f.subplots_adjust(right=0.88)
    _save(f, out, "chart_reach_learning_curve.png")


def tracking(runs: Path, out: Path, settled: Settled) -> None:
    """ArmJointTrack's mean |error| per joint, nominal vs DR, against the fixed-lead baseline."""
    f, ax = _figure("Single-joint tracking: a fraction of a degree",
                    "Mean |error| following a random smooth reference, last 40 training iterations, seed 0")
    width = 0.17
    ax.set_xlim(-0.6, len(TRACK_JOINTS) - 0.4)
    ax.set_ylim(0, 0.65)
    for ji, joint in enumerate(TRACK_JOINTS):
        for si, (suffix, colour) in enumerate((("", NOMINAL), ("_dr", DR))):
            _, y = scalars(_need(runs / f"track_{joint}{suffix}_s0"), "Metrics/abs_error_deg")
            v, x = float(np.median(y[-40:])), ji + (si - 0.5) * (width + 0.03)
            _column(ax, x, v, width, colour)
            ax.text(x, v + 0.012, f"{v:.2f}°", ha="center", va="bottom", fontsize=12, color=INK)
    ax.axhline(FIXED_LEAD_DEG, color=INK2, lw=1.2)
    ax.text(len(TRACK_JOINTS) - 0.4, FIXED_LEAD_DEG - 0.015,
            f"baseline: command the reference 100 ms ahead, {FIXED_LEAD_DEG:.2f}°", ha="right", va="top",
            fontsize=11.5, color=INK2)
    ax.set_xticks(range(len(TRACK_JOINTS)), list(TRACK_JOINTS.values()), fontsize=13.5, color=INK)
    ax.set_ylabel("mean tracking error (deg)")
    ax.grid(axis="x", visible=False)
    _header_legend(f)
    _save(f, out, "chart_tracking_error.png")


def pose_versions(runs: Path, out: Path, settled: Settled) -> None:
    """The ArmReachPose reward designs on one plane: settled position error against orientation error."""
    f, ax = _figure("Pose reach: three reward designs",
                    "Median settled error after each 10 s target, nominal policies, one dot per seed")
    any_found = False
    for name, (prefix, ckpt, colour, label) in POSE_VERSIONS.items():
        pts = [settled("ArmReachPose", r / ckpt) for r in _runs(runs, prefix) if (r / ckpt).exists()]
        if not pts:
            continue
        any_found = True
        mm, deg = [p["distance_mm_median"] for p in pts], [p["angle_deg_median"] for p in pts]
        ax.scatter(mm, deg, s=110, color=colour, edgecolor=SURFACE, lw=2, zorder=3, label=name)
        x, y = float(np.median(mm)), float(np.median(deg))
        right = x < 40
        ax.annotate(label, (x, y), xytext=(18 if right else 0, 0 if right else 16), textcoords="offset points",
                    ha="left" if right else "center", va="center", fontsize=12.5, color=INK)
    if not any_found:
        raise FileNotFoundError("pose runs")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(5, 250)
    ax.set_ylim(1, 60)
    ax.set_xticks([5, 10, 20, 50, 100, 200], ["5", "10", "20", "50", "100", "200"])
    ax.set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_xlabel("position error (mm)")
    ax.set_ylabel("orientation error (deg)")
    ax.fill_between([5, 20], 1, 10, color=AQUA, alpha=0.08, lw=0)
    ax.text(5.4, 1.15, "good on both", fontsize=11.5, color=INK2)
    ax.legend(loc="upper right", fontsize=12, markerscale=0.8)
    _save(f, out, "chart_pose_versions.png")


def pose_curves(runs: Path, out: Path, settled: Settled) -> None:
    """What each ArmReachPose version learned over training: final distance and final angle, seed 0."""
    f, axes = plt.subplots(1, 2, figsize=(W, H), dpi=DPI)
    f.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.15, wspace=0.28)
    f.text(0.08, 0.93, "Each version learns a different half", fontsize=19, fontweight="semibold", ha="left")
    f.text(0.08, 0.875, "Trainer's metrics at each episode's end over training, nominal seed 0", fontsize=12.5,
           color=INK2, ha="left")
    found = [(name, runs / f"{prefix}0", colour) for name, (prefix, _, colour, _) in POSE_VERSIONS.items()
             if (runs / f"{prefix}0").is_dir()]
    if not found:
        raise FileNotFoundError("pose runs")
    for ax, tag, title, scale in ((axes[0], "Metrics/distance", "tip distance (cm)", 100.0),
                                  (axes[1], "Metrics/angle_deg", "orientation error (deg)", 1.0)):
        for name, run, colour in found:
            steps, y = scalars(run, tag)
            ys = _smooth(y * scale, 51)
            ax.plot(steps, ys, color=colour, lw=2, label=name)
            ax.text(steps[-1] + 40, ys[-1], name, va="center", fontsize=12, color=INK2)
        ax.set_xlim(0, 3300)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("training iteration")
        ax.set_title(title, fontsize=13, color=INK, pad=8, loc="left")
    axes[1].legend(loc="upper right", fontsize=11.5)
    _save(f, out, "chart_pose_training_curves.png")


def workspace(runs: Path, out: Path, settled: Settled) -> None:
    """Where the full arm can hold itself, over shoulder x elbow (actuator.holdable, base_yaw at 0)."""
    m = scene.arm("full").compile()
    d = mujoco.MjData(m)
    (s_lo, s_hi), (e_lo, e_hi) = m.joint("shoulder_pitch").range, m.joint("elbow_pitch").range
    s, e = np.linspace(s_lo, s_hi, 220), np.linspace(e_lo, e_hi, 220)
    ok = np.array([[actuator.holdable(m, [0.0, si, ei], data=d) for si in s] for ei in e])
    f, ax = _figure("Where the full arm can hold itself",
                    f"{ok.mean():.0%} of shoulder × elbow poses keep every motor under 80 % of its torque cap")
    ax.imshow(ok, origin="lower", extent=np.degrees([s_lo, s_hi, e_lo, e_hi]), aspect="auto",
              cmap=ListedColormap([NEUTRAL, BLUE_100]), interpolation="nearest")
    ax.contour(np.degrees(s), np.degrees(e), ok.astype(float), levels=[0.5], colors=[BLUE], linewidths=2)
    ax.grid(False)
    ax.set_xlabel("shoulder pitch (deg)")
    ax.set_ylabel("elbow pitch (deg)")
    ax.text(np.degrees(s_lo) + 8, np.degrees(e_hi) - 18, "holds itself", fontsize=13, color=INK)
    handles = [Rectangle((0, 0), 1, 1, fc=BLUE_100, ec=BLUE), Rectangle((0, 0), 1, 1, fc=NEUTRAL)]
    ax.legend(handles, ["holdable (20 % torque headroom)", "too heavy for the shoulder, or tip below 5 cm"],
              loc="lower center", bbox_to_anchor=(0.5, -0.42), ncols=2, fontsize=11.5)
    f.subplots_adjust(bottom=0.26)
    _save(f, out, "chart_holdable_workspace.png")


def targets_3d(runs: Path, out: Path, settled: Settled) -> None:
    """ArmReach3's 4096 targets (tasks.reach_bank) in 3D, coloured by height."""
    _, tips = tasks.reach_bank()
    f = plt.figure(figsize=(W, H), dpi=DPI)
    f.text(0.06, 0.93, f"{len(tips)} reach targets, all reachable and holdable", fontsize=19, fontweight="semibold",
           ha="left")
    f.text(0.06, 0.875, "Tip positions of random poses the arm can hold, coloured by height", fontsize=12.5,
           color=INK2, ha="left")
    ax = cast("Axes3D", f.add_axes((-0.06, -0.06, 1.12, 0.98), projection="3d"))
    ax.set_facecolor(SURFACE)
    cmap = LinearSegmentedColormap.from_list("blue", ["#b7d3f6", BLUE, "#0d366b"])  # the sequential blue ramp
    ax.scatter(tips[:, 0], tips[:, 1], tips[:, 2], c=tips[:, 2], cmap=cmap, s=6, alpha=0.8, lw=0)
    ax.scatter([0], [0], [0], color=INK, s=70, marker="s")
    ax.text(0.06, 0.0, 0.0, "  arm base", fontsize=11.5, color=INK, ha="left", va="center")
    for axis in cast("list[axis3d.Axis]", [ax.xaxis, ax.yaxis, ax.zaxis]):   # the 3-D axes, typed as Axes' own
        axis.set_pane_color((0.99, 0.99, 0.985, 1.0))
        axis._axinfo["grid"]["color"] = GRID   # ty: ignore[invalid-assignment]  # private, typed loosely: no public setter for a 3-D grid
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zlabel("height (m)", color=INK2, labelpad=8)
    ax.view_init(elev=22, azim=-60)
    ax.set_box_aspect((np.ptp(tips[:, 0]), np.ptp(tips[:, 1]), np.ptp(tips[:, 2]) + 0.05), zoom=0.95)
    _save(f, out, "chart_reach_targets_3d.png")


def scc_speed(runs: Path, out: Path, settled: Settled) -> None:
    """Simulated steps per second of each ArmReach3 run on SCC, by GPU (trainer's Perf/total_fps)."""
    rows = []
    for prefix, kind in (("reach3_s", "nominal"), ("reach3_dr_s", "DR")):
        for run in _runs(runs, prefix):
            log = run.with_suffix(".log")
            _, fps = scalars(run, "Perf/total_fps")
            rows.append((job_gpu(log.read_text()) if log.exists() else "?", kind, float(np.median(fps[10:]))))
    if not rows:
        raise FileNotFoundError("reach3 runs")
    rows.sort(key=lambda r: r[2])
    f, ax = _figure("Training on BU SCC GPUs", "3-DOF reach, 4096 parallel arms: simulated steps per second, one run per bar")
    for i, (_, kind, fps) in enumerate(rows):
        ax.barh(i, fps / 1e3, height=0.5, color=NOMINAL if kind == "nominal" else DR)
        ax.text(fps / 1e3 + 6, i, f"{fps / 1e3:.0f}k", va="center", fontsize=12, color=INK)
    ax.set_yticks(range(len(rows)), [f"{g} · {k}" for g, k, _ in rows], fontsize=12.5, color=INK)
    ax.set_xlabel("simulated steps per second (thousands)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(r[2] for r in rows) / 1e3 * 1.18)
    f.subplots_adjust(left=0.2)
    ax.legend([Rectangle((0, 0), 1, 1, fc=NOMINAL), Rectangle((0, 0), 1, 1, fc=DR)], ["nominal", "domain randomization"],
              loc="lower right", fontsize=12)
    _save(f, out, "chart_scc_training_speed.png")


def headline_tiles(runs: Path, out: Path, settled: Settled) -> None:
    """Four headline numbers, each computed from the runs: settled error, speed, training time, parallel arms."""
    from simgap.sim.train import ReachRunnerCfg

    nominal = _runs(runs, "reach3_s")
    every = nominal + _runs(runs, "reach3_dr_s")
    if not nominal:
        raise FileNotFoundError("reach3 runs")
    error = np.median([settled("ArmReach3", r / REACH_CHECKPOINT)["distance_mm_median"] for r in nominal])
    fps = max(float(np.median(scalars(r, "Perf/total_fps")[1][10:])) for r in every)
    minutes = min(job_minutes(r.with_suffix(".log").read_text()) for r in every if r.with_suffix(".log").exists())
    tiles = [(f"{error:.0f} mm", "settled reach error\nin simulation"),
             (f"{fps / 1e3:.0f}k", "simulated steps\nper second, one GPU"),
             (f"{minutes:.0f} min", "to train a reach\npolicy (147M steps)"),
             (f"{ReachRunnerCfg().nworld:,}", "arms simulated\nin parallel")]
    fw, fh = W, H * 0.55
    f = plt.figure(figsize=(fw, fh), dpi=DPI)
    for i, (big, small) in enumerate(tiles):
        x = 0.02 + i * 0.245
        f.patches.append(FancyBboxPatch((x, 0.1), 0.225, 0.8, boxstyle="round,pad=0,rounding_size=0.015",
                                        mutation_aspect=fw / fh, transform=f.transFigure, fc="#f4f4f1", ec="none"))
        f.text(x + 0.02, 0.58, big, fontsize=32, fontweight="semibold", color=INK, ha="left", va="center")
        f.text(x + 0.02, 0.28, small, fontsize=11.5, color=INK2, ha="left", va="center", linespacing=1.35)
    _save(f, out, "tiles_headline_numbers.png")


CHARTS: dict[str, Callable[[Path, Path, Settled], None]] = {
    "reach_settled": reach_settled, "reach_learning": reach_learning, "tracking": tracking,
    "pose_versions": pose_versions, "pose_curves": pose_curves, "workspace": workspace, "targets_3d": targets_3d,
    "scc_speed": scc_speed, "tiles": headline_tiles,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Regenerate the sim result charts from the training runs.")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="the training runs (default: runs)")
    parser.add_argument("--out", type=Path, default=Path("runs/presentation"), help="where the PNGs go")
    parser.add_argument("--only", nargs="+", choices=list(CHARTS), help="just these charts")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    _style()
    settled = Settled(args.out / "settled.json")
    for name in args.only or list(CHARTS):
        try:
            CHARTS[name](args.runs, args.out, settled)
        except FileNotFoundError as missing:
            print(f"skipped {name}: no {missing} under {args.runs}", flush=True)


if __name__ == "__main__":
    main()
