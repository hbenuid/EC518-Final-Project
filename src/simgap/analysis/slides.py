"""The presentation's result charts (Dec 9): E2 on the real arm, the gap the delta model closes, and how well the sim
predicts the arm, regenerated from the raw sessions and named runs (AGENTS.md "Data").

    uv run python -m simgap.analysis.slides                      # every chart, into runs/presentation/slides/
    uv run python -m simgap.analysis.slides --only settled wiggle

Inputs: E2's sessions (`e2_scores.SESSIONS`), scored as `simgap.analysis.e2_scores` scores them; each method's
policy, read from its trials' `meta.json`; the delta model's clips (`simgap.methods.delta_data`) and its pick,
`DELTA`. Two inputs are slow, so they are cached in `<out>/cache.json` by file and modification time: the policies'
settled distances in sim (`simgap.sim.evaluate`, 128 worlds, the plain sim and the sim with Δ, about 40 s each) and
the clips replayed with and without Δ (`simgap.analysis.delta_view`).

Charts are 1600 x 900 PNGs on white, minimal for slides: no grid, no axis where the marks carry their own numbers, one
accent colour for the result (nominal + Δ, or the sim with Δ) and grey for everything it is compared with. Each
chart's title is set as the deck's slide titles are (Arial 28 pt, its ink, where the deck's title box puts its text),
since the deck places a chart where a title would go (`runs/presentation/build_pptx.py`, `chart_slide`). The accent
and the grey differ in lightness, not only hue, and every mark is also named by its axis or a label.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path as Path_

from simgap.analysis import e2_scores as E
from simgap.record import recorder

REPO = Path(__file__).resolve().parents[3]
DELTA = Path("runs/delta_v1_s2/model_999.pt")   # our pick, Dec 9 (docs/project-log.md P6)
SIM_WORLDS = 128
FULL_ROUND = 6   # a round of fewer runs (Lab 2's first DR round, cut by the power after 3) gets no round median

# The deck's inks (build_pptx.py: INK, MUTED), a grey for what the result is compared with, and one accent.
SURFACE, INK, INK2, MUTED, LINE = "#ffffff", "#1e252b", "#595959", "#8c8c8c", "#d9d9d9"
GREY, ACCENT = "#c4c4c4", "#1757ac"
METHODS = {   # E2's methods in the order the slides tell them
    "nominal": "Nominal",
    "dr": "DR",
    "dr_delta": "DR + Δ",
    "nominal_delta": "Nominal + Δ",
}
HERO = "nominal_delta"
JOINT_NAMES = {"base_yaw": "base yaw", "shoulder_pitch": "shoulder", "elbow_pitch": "elbow",
               "forearm_roll": "forearm roll", "wrist_pitch": "wrist pitch"}
W, H, DPI = 8.0, 4.5, 200
# The deck draws a chart 7.86 in wide from its title box's corner; its titles are Arial 28 pt, inset 0.1 in, 0.05 in.
DECK_SCALE = 7.86 / W
TITLE_PT, TITLE_X, TITLE_Y = 28 / DECK_SCALE, 0.1 / DECK_SCALE / W, 1 - 0.05 / DECK_SCALE / H


def _colour(method: str) -> str:
    return ACCENT if method == HERO else GREY


def _style() -> None:
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 14, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": LINE,
        "axes.linewidth": 1.2, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
        "ytick.labelcolor": MUTED, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "legend.frameon": False, "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.labelsize": 15, "ytick.labelsize": 13, "xtick.major.pad": 8,
    })


# ---- inputs -----------------------------------------------------------------------------------------------------------


class Cache:
    """Slow results on disk, each under a key that names its inputs and their modification times."""

    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else {}

    def __call__(self, key: str, compute: Callable[[], object]):
        if key not in self.data:
            self.data[key] = compute()
            self.path.write_text(json.dumps(self.data, indent=1) + "\n")
        return self.data[key]


def _stamp(path: Path) -> str:
    return f"{path.resolve()}@{path.stat().st_mtime_ns}"


@dataclass
class Inputs:
    scores: list[E.Score]
    checkpoints: dict[str, Path]   # method -> the policy its trials ran
    cache: Cache

    @classmethod
    def load(cls, cache: Cache) -> Inputs:
        scorer = E.Scorer()
        scores, checkpoints = [], {}
        for name in E.SESSIONS:
            session = recorder.data_root() / name
            for trial in E.scored_trials(session):
                scores.append(scorer.score(session, trial))
                meta = json.loads((session / trial / "meta.json").read_text())
                ckpt = (REPO / meta["policy"]["checkpoint"]).resolve()   # stored relative or absolute
                if checkpoints.setdefault(scores[-1].method, ckpt) != ckpt:
                    raise ValueError(f"{trial} ran {ckpt}, not {checkpoints[scores[-1].method]}")
        return cls(scores, checkpoints, cache)

    def of(self, method: str) -> list[E.Score]:
        return [s for s in self.scores if s.method == method]

    def common_targets(self) -> list[str]:
        """The test targets OptiTrack scored for every method."""
        sets = [set(E.per_target(self.scores, m)) for m in METHODS]
        return sorted(set.intersection(*sets))

    def round_medians(self, method: str) -> list[float]:
        """Each full round's median OptiTrack distance, mm."""
        out = []
        for rnd in E.rounds(self.scores, method):
            real = [s.real_mm for s in rnd if np.isfinite(s.real_mm)]
            if len(rnd) >= FULL_ROUND and real:
                out.append(float(np.median(real)))
        return out

    def sim_settled(self, method: str, with_delta: bool) -> float:
        """The method's policy's median settled distance in the nominal sim, plain or with Δ, mm."""
        ckpt = self.checkpoints[method]
        env = "ArmReachPoseDash10-Delta" if with_delta else "ArmReachPoseDash10"
        key = f"sim|{env}|{_stamp(ckpt)}|{_stamp(REPO / DELTA) if with_delta else ''}|{SIM_WORLDS}"

        def run() -> float:
            from simgap.sim import evaluate

            print(f"  evaluating {ckpt.relative_to(REPO)} in {env}", flush=True)
            if with_delta:
                settled = evaluate.evaluate(env, ckpt, nworld=SIM_WORLDS, delta_policy=str(REPO / DELTA))
            else:
                settled = evaluate.evaluate(env, ckpt, nworld=SIM_WORLDS)
            return settled.summary()["distance_mm_median"]

        return float(self.cache(key, run))

    def delta_replays(self) -> dict[str, list[float]]:
        """Per corrected joint, the RMS of the sim from OptiTrack over the clips replayed whole, deg, mean over the
        clips: {"original": [...], "with_delta": [...]}."""
        from simgap.methods import delta

        key = f"replay|{_stamp(delta.CLIPS)}|{_stamp(REPO / DELTA)}"

        def run() -> dict[str, list[float]]:
            from simgap.analysis import delta_view

            with np.load(delta.CLIPS) as f:
                names = [str(n) for n in f["names"]]
            print(f"  replaying {len(names)} clips with and without {DELTA}", flush=True)
            with ProcessPoolExecutor(8) as pool:
                rms = list(pool.map(delta_view._scores, [delta.CLIPS] * len(names), names,
                                    [[REPO / DELTA]] * len(names)))
            return {"original": np.mean([r[0] for r in rms], axis=0).tolist(),
                    "with_delta": np.mean([r[1] for r in rms], axis=0).tolist()}

        return self.cache(key, run)


def clip_gap() -> tuple[list[str], np.ndarray, float]:
    """From the delta model's clips (the DR policy's 30 training runs, Lab 1): the corrected joints, OptiTrack's angle
    minus the encoder's per joint, mean, deg, and the clips' length, minutes."""
    from simgap.methods import delta

    with np.load(delta.CLIPS) as f:
        idx = [list(f["joints"]).index(j) for j in delta.DELTA_JOINTS]
        gap = np.degrees(f["q_real"][:, idx] - f["q_enc"][:, idx])
        t, starts = f["t_ns"], f["starts"]
        minutes = sum(int(t[b - 1] - t[a]) for a, b in itertools.pairwise(starts)) / 60e9
    return list(delta.DELTA_JOINTS), np.nanmean(gap, axis=0), minutes


# ---- drawing ------------------------------------------------------------------------------------------------------------


def _figure(title: str, caption: str = "", ncols: int = 1, left: float = 0.03, top: float = 0.74,
            bottom: float = 0.1, **kw):
    """A slide chart: the takeaway as its title, set as the deck's titles are, and a one-line caption saying what is
    plotted. Lay out before drawing columns (`_column` sizes its corners from the axes' final size)."""
    f, ax = plt.subplots(1, ncols, figsize=(W, H), dpi=DPI, **kw)
    f.text(TITLE_X, TITLE_Y, title, fontsize=TITLE_PT, color=INK, ha="left", va="top")
    if caption:
        f.text(TITLE_X, 0.872, caption, fontsize=14, color=MUTED, ha="left", va="top")
    f.subplots_adjust(left=left, right=0.98, top=top, bottom=bottom)
    return f, ax


def _column(ax, x: float, height: float, width: float, colour: str, radius_px: float = 6.0) -> None:
    """A column with rounded top corners and a square base, one path. Call it once the axes' limits and size are
    final: the corners are sized in pixels."""
    (x0, y0), (x1, y1) = ax.transData.inverted().transform([(0, 0), (1, 1)])
    rx = min(abs(x1 - x0) * radius_px, width / 2)
    ry = min(abs(y1 - y0) * radius_px, abs(height) / 2)
    a, b = x - width / 2, x + width / 2
    verts = [(a, 0), (a, height - ry), (a, height), (a + rx, height), (b - rx, height), (b, height), (b, height - ry),
             (b, 0), (a, 0)]
    codes = [Path_.MOVETO, Path_.LINETO, Path_.CURVE3, Path_.CURVE3, Path_.LINETO, Path_.CURVE3, Path_.CURVE3,
             Path_.LINETO, Path_.CLOSEPOLY]
    ax.add_patch(PathPatch(Path_(verts, codes), fc=colour, ec="none", lw=0))


def _columns(ax, names: list[str], values, colours: list[str], labels: list[str], strong: list[bool],
             width: float = 0.58) -> None:
    """Labelled columns on a bare baseline: no y axis, the numbers on the marks."""
    values = np.asarray(values, float)
    ax.set_xlim(-0.6, len(values) - 0.4)
    ax.set_ylim(0, values.max() * 1.22)
    ax.set_yticks([])
    pad = values.max() * 0.03
    for x, (v, c, label, bold) in enumerate(zip(values, colours, labels, strong, strict=True)):
        _column(ax, x, float(v), width, c)
        ax.text(x, v + pad, label, ha="center", va="bottom", fontsize=16 if bold else 15,
                fontweight="bold" if bold else "normal", color=INK if bold else INK2)
    ax.set_xticks(range(len(values)), names)


def _bare(ax, x: bool = False) -> None:
    """No spines, no ticks; with x, keep a light x axis."""
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_visible(x)
    ax.set_yticks([])
    if not x:
        ax.set_xticks([])


def _p(p: float) -> str:
    return f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


def _save(f, out: Path, name: str) -> None:
    f.savefig(out / name, dpi=DPI)
    plt.close(f)
    print("wrote", out / name, flush=True)


# ---- the charts ---------------------------------------------------------------------------------------------------------


def joint_gap(d: Inputs, out: Path) -> None:
    """OptiTrack's angle minus the encoder's, per joint, over the delta model's clips."""
    joints, gap, minutes = clip_gap()
    f, ax = _figure("The gap sits in the shoulder and elbow",
                    f"Joint angle by OptiTrack minus by the encoder, mean over {minutes:.0f} min of training runs")
    big = [abs(g) > 2 for g in gap]
    _columns(ax, [JOINT_NAMES[j] for j in joints], gap, [ACCENT if b else GREY for b in big],
             [f"{g:+.1f}°" for g in gap], big)
    _save(f, out, "chart_joint_gap.png")


def hidden_gap(d: Inputs, out: Path) -> None:
    """Where the encoders put the settled tip against where OptiTrack saw it, per method."""
    f, ax = _figure("The encoders can't see the gap",
                    "Settled distance from the target on the real arm, median over the test runs", left=0.2)
    methods = list(METHODS)
    for i, m in enumerate(methods):
        y = len(methods) - 1 - i
        runs = d.of(m)
        enc = float(np.median([s.enc_mm for s in runs]))
        real = float(np.median([s.real_mm for s in runs if np.isfinite(s.real_mm)]))
        c = ACCENT if m == HERO else MUTED
        ax.plot([enc, real], [y, y], color=LINE, lw=2.5, zorder=1, solid_capstyle="butt")
        ax.scatter([enc], [y], s=150, facecolor=SURFACE, edgecolor=c, linewidth=2.4, zorder=3)
        ax.scatter([real], [y], s=150, color=c, zorder=3)
        ax.text(enc, y + 0.2, f"{enc:.0f}", ha="center", va="bottom", fontsize=14, color=INK2)
        ax.text(real, y + 0.2, f"{real:.0f} mm", ha="center", va="bottom", fontsize=15, color=INK, fontweight="bold")
        if i == 0:   # the top row names its two marks
            ax.text(enc, y + 0.62, "encoders", ha="center", va="bottom", fontsize=13, color=MUTED)
            ax.text(real, y + 0.62, "OptiTrack", ha="center", va="bottom", fontsize=13, color=MUTED)
    _bare(ax)
    ax.set_yticks(range(len(methods)), [METHODS[m] for m in reversed(methods)])
    ax.tick_params(axis="y", labelsize=15, labelcolor=INK2, pad=14)
    ax.set_xlim(15, 85)
    ax.set_ylim(-0.5, len(methods) + 0.05)
    _save(f, out, "chart_e2_hidden_gap.png")


def delta_fit(d: Inputs, out: Path) -> None:
    """The sim's distance from OptiTrack per joint, the clips replayed as told and with Δ."""
    from matplotlib.patches import Rectangle

    from simgap.methods import delta

    r = d.delta_replays()
    orig, fixed = np.array(r["original"]), np.array(r["with_delta"])
    f, ax = _figure("Δ brings the sim onto the real arm",
                    "Training runs replayed in sim: error from OptiTrack per joint, RMS")
    names = [JOINT_NAMES[j] for j in delta.DELTA_JOINTS] + ["mean"]
    orig, fixed = np.append(orig, orig.mean()), np.append(fixed, fixed.mean())
    xs = np.arange(len(names), dtype=float)
    xs[-1] += 0.35   # the mean set apart
    w = 0.36
    ax.set_xlim(-0.6, xs[-1] + 0.6)
    ax.set_ylim(0, orig.max() * 1.2)
    _bare(ax, x=True)
    pad = orig.max() * 0.03
    for x, a, b in zip(xs, orig, fixed, strict=True):
        _column(ax, x - w / 2 - 0.015, float(a), w, GREY)
        _column(ax, x + w / 2 + 0.015, float(b), w, ACCENT)
        ax.text(x - w / 2 - 0.015, a + pad, f"{a:.1f}°", ha="center", va="bottom", fontsize=13, color=INK2)
        ax.text(x + w / 2 + 0.015, b + pad, f"{b:.1f}°", ha="center", va="bottom", fontsize=13, color=INK,
                fontweight="bold")
    ax.set_xticks(xs, names)
    f.legend([Rectangle((0, 0), 1, 1, fc=GREY), Rectangle((0, 0), 1, 1, fc=ACCENT)], ["original sim", "sim + Δ"],
             loc="upper right", bbox_to_anchor=(0.985, 0.8), ncols=2, fontsize=14, handlelength=1.0,
             columnspacing=1.4, labelcolor=INK2)
    _save(f, out, "chart_delta_fit.png")


def sim_predicts(d: Inputs, out: Path) -> None:
    """Each policy's settled distance predicted by the plain sim and by the sim with Δ, beside the real arm's."""
    f, ax = _figure("The sim with Δ predicts the real arm",
                    "Settled distance from the target (mm): each sim's median, and the real arm's per round", left=0.2,
                    bottom=0.12)
    methods = list(METHODS)
    for i, m in enumerate(methods):
        y = len(methods) - 1 - i
        plain, with_delta = d.sim_settled(m, False), d.sim_settled(m, True)
        real = d.round_medians(m)
        ax.plot([min(real), max(real)], [y, y], color=LINE, lw=12, solid_capstyle="round", zorder=1)
        ax.scatter(real, [y] * len(real), s=55, color=INK2, zorder=3)
        ax.scatter([plain], [y], s=140, color=GREY, zorder=2)
        ax.scatter([with_delta], [y], s=170, facecolor="none", edgecolor=ACCENT, linewidth=2.6, zorder=4)
        if i == 0:   # the top row names the marks
            ax.text(plain, y + 0.25, "plain sim", ha="center", va="bottom", fontsize=13, color=MUTED)
            ax.text(float(np.mean(real)), y + 0.25, "real arm", ha="center", va="bottom", fontsize=13, color=INK2)
            ax.text(with_delta, y - 0.27, "sim + Δ", ha="center", va="top", fontsize=13, color=ACCENT,
                    fontweight="bold")
    _bare(ax, x=True)
    ax.set_yticks(range(len(methods)), [METHODS[m] for m in reversed(methods)])
    ax.tick_params(axis="y", labelsize=15, labelcolor=INK2, pad=14)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.tick_params(axis="x", labelsize=13, labelcolor=MUTED)
    ax.set_xlim(0, 88)
    ax.set_ylim(-0.5, len(methods) - 0.35)
    _save(f, out, "chart_sim_predicts_real.png")


def settled(d: Inputs, out: Path) -> None:
    """Each method's settled distance by OptiTrack on the targets every method was scored on, with the tests."""
    common = d.common_targets()
    f, ax = _figure("Nominal + Δ settles closest",
                    f"Settled distance from the target on the real arm, mean over {len(common)} test targets")
    methods = list(METHODS)
    means = [float(np.mean([E.per_target(d.scores, m)[r] for r in common])) for m in methods]
    _columns(ax, [METHODS[m] for m in methods], means, [_colour(m) for m in methods],
             [f"{v:.0f} mm" for v in means], [m == HERO for m in methods])
    hero = methods.index(HERO)
    tests = [E.compare(d.scores, HERO, base) for base in ("nominal", "dr")]
    note = "\n".join(f"{_p(c.p)} vs {b}" for c, b in zip(tests, ("Nominal", "DR"), strict=True))
    ax.text(hero, means[hero] + max(means) * 0.2, note, ha="center", va="bottom", fontsize=12.5, color=MUTED,
            linespacing=1.4)
    _save(f, out, "chart_e2_settled.png")


def paired(d: Inputs, out: Path) -> None:
    """Target by target: each baseline against nominal + Δ."""
    f, axes = _figure("Target by target, Δ moves the tip closer",
                      "Settled distance from the target on the real arm (mm), one line per test target",
                      ncols=2, sharey=True, left=0.06, top=0.7)
    nd = E.per_target(d.scores, HERO)
    for ax, base in zip(axes, ("nominal", "dr"), strict=True):
        c = E.compare(d.scores, HERO, base)
        b = E.per_target(d.scores, base)
        for r in c.targets:
            ax.plot([0, 1], [b[r], nd[r]], color=LINE, lw=1.8, zorder=1)
        ax.scatter([0] * len(c.targets), [b[r] for r in c.targets], s=45, color=MUTED, zorder=2)
        ax.scatter([1] * len(c.targets), [nd[r] for r in c.targets], s=45, color=ACCENT, zorder=2)
        ax.plot([0, 1], [c.mean_b_mm, c.mean_a_mm], color=INK, lw=3, zorder=3, solid_capstyle="round")
        ax.text(-0.08, c.mean_b_mm, f"{c.mean_b_mm:.0f}", ha="right", va="center", fontsize=15, fontweight="bold")
        ax.text(1.08, c.mean_a_mm, f"{c.mean_a_mm:.0f}", ha="left", va="center", fontsize=15, fontweight="bold")
        ax.set_title(f"closer on {c.a_better} of {len(c.targets)} · {_p(c.p)}", fontsize=14, color=MUTED, loc="center",
                     pad=12)
        _bare(ax, x=True)
        ax.set_xticks([0, 1], [METHODS[base], METHODS[HERO]])
        ax.set_xlim(-0.4, 1.4)
    axes[0].set_ylim(0, 90)
    axes[0].set_yticks([0, 40, 80])
    axes[0].tick_params(axis="y", labelsize=13, labelcolor=MUTED)
    f.subplots_adjust(wspace=0.1)
    _save(f, out, "chart_e2_paired.png")


def wiggle(d: Inputs, out: Path) -> None:
    """How much the tip still moves while it holds a target, per method."""
    f, ax = _figure("Nominal + Δ holds the stillest",
                    "How much the real tip moves while holding a target, median over the test runs")
    methods = list(METHODS)
    med = [float(np.median([s.spread_mm for s in d.of(m) if np.isfinite(s.spread_mm)])) for m in methods]
    _columns(ax, [METHODS[m] for m in methods], med, [_colour(m) for m in methods], [f"{v:.0f} mm" for v in med],
             [m == HERO for m in methods])
    _save(f, out, "chart_e2_wiggle.png")


def tiles(d: Inputs, out: Path) -> None:
    """The headline numbers, each computed from the sessions and runs."""
    vs_m0, vs_m1 = E.compare(d.scores, HERO, "nominal"), E.compare(d.scores, HERO, "dr")
    r = d.delta_replays()
    _, _, minutes = clip_gap()
    closer = 1 - vs_m0.mean_a_mm / vs_m0.mean_b_mm
    items = [(f"{closer:.0%}", f"closer to the target\nthan nominal\n{vs_m0.mean_a_mm:.0f} vs {vs_m0.mean_b_mm:.0f} mm"),
             (f"{vs_m0.a_better} of {len(vs_m0.targets)}",
              f"targets closer than\nnominal, {_p(vs_m0.p)}\n{vs_m1.a_better} of {len(vs_m1.targets)} vs DR"),
             (f"{np.mean(r['with_delta']):.1f}°", f"sim vs real arm with Δ\n{np.mean(r['original']):.1f}° without"),
             (f"{minutes:.0f} min", "of real-arm data\nto fit Δ")]
    fw, fh = W, H * 0.55
    f = plt.figure(figsize=(fw, fh), dpi=DPI)
    for i, (big, small) in enumerate(items):
        x = 0.02 + i * 0.245
        f.patches.append(FancyBboxPatch((x, 0.1), 0.225, 0.8, boxstyle="round,pad=0,rounding_size=0.015",
                                        mutation_aspect=fw / fh, transform=f.transFigure, fc="#f5f5f5", ec="none"))
        f.text(x + 0.02, 0.66, big, fontsize=30, fontweight="bold", color=ACCENT if i == 0 else INK, ha="left",
               va="center")
        f.text(x + 0.02, 0.43, small, fontsize=10.5, color=INK2, ha="left", va="top", linespacing=1.35)
    _save(f, out, "tiles_results.png")


CHARTS: dict[str, Callable[[Inputs, Path], None]] = {
    "hidden_gap": hidden_gap, "settled": settled, "paired": paired, "wiggle": wiggle, "sim_predicts": sim_predicts,
    "joint_gap": joint_gap, "delta_fit": delta_fit, "tiles": tiles,
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=REPO / "runs" / "presentation" / "slides", help="where the PNGs go")
    ap.add_argument("--only", nargs="+", choices=list(CHARTS), help="just these charts")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    _style()
    d = Inputs.load(Cache(args.out / "cache.json"))
    for name in args.only or list(CHARTS):
        CHARTS[name](d, args.out)


if __name__ == "__main__":
    main()
