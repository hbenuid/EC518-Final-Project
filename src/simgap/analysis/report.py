"""The report's figures and tables (docs/project-log.md P10), regenerated from the raw sessions, the delta model's clips and the
named runs (AGENTS.md "Data"). Nothing in `report/generated/` or the figures it writes is edited by hand.

    uv run python -m simgap.analysis.report                    # everything, into report/figures and report/generated
    uv run python -m simgap.analysis.report --only gap e2

What it reads:
- the delta model's clips (`simgap.methods.delta_data`): the DR policy's 30 training runs of Lab 1, with OptiTrack's
  joint angles, the encoders' and the nominal sim's replay of the commands, side by side. They give the **gap split**
  (docs/experiments.md "Definitions"): e_motor = encoder - sim, e_drive = OptiTrack - encoder, e_total = OptiTrack -
  sim, per joint, over every moment OptiTrack saw the joint. wrist_roll is left out: its drive slipped (docs/project-log.md P8).
- the clips replayed whole in sim, as told and with Δ (`simgap.analysis.delta_view`, through `slides.Inputs`).
- E2's sessions, scored as `simgap.analysis.e2_scores` scores them, and each method's policy in sim
  (`simgap.sim.evaluate`, 128 worlds, the plain sim and the sim with Δ).

Slow results are cached in runs/report/cache.json under keys that name their inputs and modification times
(`slides.Cache`). Figures are vector PDFs sized for IEEEtran's column (3.5 in) and text (7.16 in), set in Times at
8 pt. Colour: one dark blue for the result (the sim with Δ, nominal + Δ, OptiTrack's share of the gap), a light blue
for DR + Δ, orange for the original sim, greys for what they are compared with; every series also has its own marker
or line style, so the figures read in greyscale.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simgap.analysis import e2_scores as E
from simgap.analysis import slides as S
from simgap.record import recorder

REPO = S.REPO
FIGURES = REPO / "report" / "figures"
GENERATED = REPO / "report" / "generated"
CACHE = REPO / "runs" / "report" / "cache.json"
TRACE_CLIP = "e2_pose_dr_train-4_r2"   # the run the deck's replay video showed
PHOTO = REPO / "runs" / "presentation" / "media" / "poster_synced.png"   # Lab 2's phone frame beside the window

COL, TEXT = 3.5, 7.16   # IEEEtran conference: column and text width, in
INK, INK2, MUTED, LINE = "#1e252b", "#4d4d4d", "#8c8c8c", "#d9d9d9"
DARK, LIGHT, ORANGE = "#1757ac", "#6fa3e0", "#e0661f"   # validated together (dataviz validate_palette, all pairs)
GREY_D, GREY_L = "#5c5c5c", "#a6a6a6"

METHODS = {"nominal": "Nominal (M0)", "dr": "DR (M1)", "dr_delta": "DR + Δ (M3)", "nominal_delta": "Nominal + Δ"}
TEX = {"nominal": "Nominal (M0)", "dr": "DR (M1)", "dr_delta": r"DR\,+\,$\Delta$ (M3)",
       "nominal_delta": r"Nominal\,+\,$\Delta$"}
STYLE = {   # method -> colour, marker
    "nominal": (GREY_D, "o"), "dr": (GREY_L, "s"), "dr_delta": (LIGHT, "^"), "nominal_delta": (DARK, "D"),
}
LABS = {"2026-12-08_e2": "Lab 1", "2026-12-09_e2": "Lab 2a", "2026-12-09_e2c": "Lab 2b"}   # E.SESSIONS, by name
JOINTS = {"base_yaw": "base yaw", "shoulder_pitch": "shoulder", "elbow_pitch": "elbow",
          "forearm_roll": "forearm roll", "wrist_pitch": "wrist pitch"}


def _style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
        "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#ececec",
        "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "lines.linewidth": 1.0,
    })


def _save(f, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    f.savefig(FIGURES / name)
    plt.close(f)
    print("wrote", (FIGURES / name).relative_to(REPO), flush=True)


def _signed(x: float) -> str:
    """One decimal with its sign, and no -0.0."""
    return f"{round(x, 1) + 0.0:+.1f}"


def _write(name: str, text: str) -> None:
    GENERATED.mkdir(parents=True, exist_ok=True)
    (GENERATED / name).write_text("% Written by `uv run python -m simgap.analysis.report`: do not edit by hand.\n"
                                  + text)
    print("wrote", (GENERATED / name).relative_to(REPO), flush=True)


# ---- inputs -----------------------------------------------------------------------------------------------------------


@dataclass
class Gap:
    joint: str
    valid: float        # share of the clips' moments OptiTrack saw the joint
    motor_mean: float   # encoder - sim, deg
    motor_rms: float
    drive_mean: float   # OptiTrack - encoder, deg
    drive_rms: float
    drive_dyn_rms: float   # OptiTrack - encoder about each run's own mean: what is left once the offset is removed
    drive_p5: float     # its 5th and 95th percentiles over the moments, deg
    drive_p95: float
    drive_r: float      # its correlation with the joint's own (encoder) angle
    total_mean: float   # OptiTrack - sim, deg
    total_rms: float


def gap_split() -> tuple[list[Gap], float, int]:
    """The gap split per corrected joint over the delta model's clips, their length (min) and number of runs."""
    from simgap.methods import delta

    with np.load(delta.CLIPS) as f:
        joints, starts = [str(j) for j in f["joints"]], f["starts"]
        q_real, qd_real, q_enc, q_sim = f["q_real"], f["qd_real"], f["q_enc"], f["q_sim"]
    _, _, minutes = S.clip_gap()
    out = []
    for j in delta.DELTA_JOINTS:
        i = joints.index(j)
        valid = np.isfinite(q_real[:, i]) & np.isfinite(qd_real[:, i])   # as delta_data's summary counts it
        motor = np.degrees(q_enc[:, i] - q_sim[:, i])
        drive = np.degrees(q_real[:, i] - q_enc[:, i])
        total = np.degrees(q_real[:, i] - q_sim[:, i])
        dyn = []
        for a, b in itertools.pairwise(starts):
            seg = drive[a:b][valid[a:b]]
            if len(seg):
                dyn.append(seg - seg.mean())
        dyn = np.concatenate(dyn)

        def rms(x: np.ndarray) -> float:
            return float(np.sqrt(np.mean(x ** 2)))

        p5, p95 = np.percentile(drive[valid], [5, 95])
        r = np.corrcoef(q_enc[valid, i], drive[valid])[0, 1]
        out.append(Gap(j, float(valid.mean()), float(motor[valid].mean()), rms(motor[valid]),
                       float(drive[valid].mean()), rms(drive[valid]), rms(dyn), float(p5), float(p95), float(r),
                       float(total[valid].mean()), rms(total[valid])))
    return out, minutes, len(starts) - 1


class Inputs(S.Inputs):
    def sim_summary(self, method: str, with_delta: bool) -> dict[str, float]:
        """The method's policy in the nominal sim, plain or with Δ: `simgap.sim.evaluate`'s summary (settled distance,
        angle and joint speed), 128 worlds, 14 s holds."""
        ckpt = self.checkpoints[method]
        env = "ArmReachPoseDash10-Delta" if with_delta else "ArmReachPoseDash10"
        stamp = S._stamp(REPO / S.DELTA) if with_delta else ""
        key = f"summary|{env}|{S._stamp(ckpt)}|{stamp}|{S.SIM_WORLDS}"

        def run() -> dict[str, float]:
            from simgap.sim import evaluate

            print(f"  evaluating {ckpt.relative_to(REPO)} in {env}", flush=True)
            if with_delta:
                return evaluate.evaluate(env, ckpt, nworld=S.SIM_WORLDS, delta_policy=str(REPO / S.DELTA)).summary()
            return evaluate.evaluate(env, ckpt, nworld=S.SIM_WORLDS).summary()

        return self.cache(key, run)

    def round_stats(self, method: str) -> list[dict[str, float | str | int]]:
        """Each round's medians over its runs: encoders, OptiTrack, spread (mm), with its session and size."""
        out = []
        for rnd in E.rounds(self.scores, method):
            real = [s.real_mm for s in rnd if np.isfinite(s.real_mm)]
            spread = [s.spread_mm for s in rnd if np.isfinite(s.spread_mm)]
            out.append({"session": rnd[0].session, "runs": len(rnd), "scored": len(real),
                        "enc": float(np.median([s.enc_mm for s in rnd])), "real": float(np.median(real)),
                        "spread": float(np.median(spread))})
        return out


def _inputs() -> Inputs:
    seed = REPO / "runs" / "presentation" / "slides" / "cache.json"
    if not CACHE.exists() and seed.exists():   # the deck's cache holds the same keys for the same inputs
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(seed, CACHE)
    return cast(Inputs, Inputs.load(S.Cache(CACHE)))   # load is S.Inputs' classmethod: it builds this class


# ---- figures and tables -------------------------------------------------------------------------------------------


def gap(d: Inputs) -> None:
    """Fig.: (a) the gap split per joint, (b) the clips replayed in sim, as told and with Δ. Table: the split."""
    from simgap.methods import delta

    rows, minutes, runs = gap_split()
    replay = d.delta_replays()
    names = [JOINTS[g.joint] for g in rows]
    x = np.arange(len(rows), dtype=float)
    f, (a, b) = plt.subplots(2, 1, figsize=(COL, 3.0), sharex=True, gridspec_kw={"hspace": 0.36})
    w = 0.26
    bars = [("encoder − sim ($e_\\mathrm{motor}$)", [g.motor_rms for g in rows], GREY_L, None),
            ("OptiTrack − encoder ($e_\\mathrm{drive}$)", [g.drive_rms for g in rows], DARK, None),
            ("OptiTrack − sim ($e_\\mathrm{total}$)", [g.total_rms for g in rows], "white", "////")]
    for k, (label, v, c, hatch) in enumerate(bars):
        a.bar(x + (k - 1) * (w + 0.02), v, w, color=c, edgecolor=INK2 if hatch else c, hatch=hatch, linewidth=0.5,
              label=label)
    for xi, g in zip(x, rows, strict=True):
        a.text(xi + w + 0.02, g.total_rms + 0.15, f"{g.total_rms:.1f}", ha="center", va="bottom", fontsize=6.5,
               color=INK2)
    a.set_ylabel("RMS (deg)")
    a.set_title("(a) Where the gap sits: Lab 1's 30 training runs", loc="left", fontsize=8)
    a.legend(loc="upper right", fontsize=6.5, handlelength=1.2, borderaxespad=0.1)
    a.set_ylim(0, max(g.total_rms for g in rows) * 1.85)
    a.tick_params(axis="x", length=0)
    a.set_yticks(range(0, 12, 2))

    orig, fixed = np.array(replay["original"]), np.array(replay["with_delta"])
    a2 = b
    a2.bar(x - 0.2, orig, 0.38, color=ORANGE, label=f"original sim (mean {orig.mean():.2f}°)")
    a2.bar(x + 0.2, fixed, 0.38, color=DARK, label=f"sim + Δ (mean {fixed.mean():.2f}°)")
    for xi, o, fx in zip(x, orig, fixed, strict=True):
        a2.text(xi - 0.2, o + 0.12, f"{o:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
        a2.text(xi + 0.2, fx + 0.12, f"{fx:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
    a2.set_ylabel("RMS from OptiTrack (deg)")
    a2.set_title("(b) The runs replayed open loop in sim, as told and with Δ", loc="left", fontsize=8)
    a2.legend(loc="upper right", fontsize=6.5, handlelength=1.2, borderaxespad=0.1)
    a2.set_ylim(0, orig.max() * 1.3)
    a2.set_xticks(x, names)
    a2.tick_params(axis="x", length=0)
    _save(f, "gap_split.pdf")
    assert list(delta.DELTA_JOINTS) == [g.joint for g in rows]

    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             (r" & \multicolumn{2}{c}{$e_\mathrm{motor}$} & \multicolumn{4}{c}{$e_\mathrm{drive}$} & "
              r"$e_\mathrm{total}$ \\ \cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(l){8-8}"),
             r"joint & mean & RMS & mean & RMS & RMS$^\ast$ & 5--95\,\% & RMS \\", r"\midrule"]
    for g in rows:
        lines.append(f"{JOINTS[g.joint]} & {_signed(g.motor_mean)} & {g.motor_rms:.1f} & {_signed(g.drive_mean)} & "
                     f"{g.drive_rms:.1f} & {g.drive_dyn_rms:.1f} & $[{g.drive_p5:.1f}, {g.drive_p95:.1f}]$ & "
                     f"{g.total_rms:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    _write("gap_split.tex", "\n".join(lines))
    print(f"  {runs} runs, {minutes:.1f} min")
    for g in rows:
        print(f"  {g.joint:15s} valid {g.valid:.1%}  motor {g.motor_mean:+.2f}/{g.motor_rms:.2f}  drive "
              f"{g.drive_mean:+.2f}/{g.drive_rms:.2f} (about each run's mean {g.drive_dyn_rms:.2f}, p5..p95 "
              f"{g.drive_p5:+.2f}..{g.drive_p95:+.2f}, r with its angle {g.drive_r:+.2f})  total "
              f"{g.total_mean:+.2f}/{g.total_rms:.2f}")
    print(f"  replays: original {np.round(orig, 2)}, with Δ {np.round(fixed, 2)}")


def trace(d: Inputs) -> None:
    """Fig.: one training run's shoulder and elbow, the encoders and both sims against OptiTrack, over time."""
    from simgap.analysis import delta_view
    from simgap.methods import delta

    clip = delta_view.load_clip(delta.CLIPS, TRACE_CLIP)
    q0, _ = delta_view.rollout(clip, None)
    q1, _ = delta_view.rollout(clip, REPO / S.DELTA)
    t = (clip["t_ns"] - clip["t_ns"][0]) / 1e9
    joints = ["shoulder_pitch", "elbow_pitch"]
    f, axes = plt.subplots(2, 1, figsize=(COL, 2.35), sharex=True, gridspec_kw={"hspace": 0.18})
    for ax, j in zip(axes, joints, strict=True):
        i = list(delta.JOINTS).index(j)
        real = clip["q_real"][:, i]
        ax.axhline(0, color=INK, lw=0.8)
        ax.plot(t, np.degrees(clip["q_enc"][:, i] - real), color=GREY_L, lw=0.9, ls=(0, (1, 1)), label="encoders")
        ax.plot(t, np.degrees(q0[:, i] - real), color=ORANGE, lw=0.9, ls="--", label="original sim")
        ax.plot(t, np.degrees(q1[:, i] - real), color=DARK, lw=1.0, label="sim + Δ")
        ax.set_ylabel(f"{JOINTS[j]} − OptiTrack\n(deg)")
        ax.set_ylim(-13.5, 6)
        ax.set_yticks([-10, -5, 0, 5])
    axes[0].legend(loc="lower left", ncols=3, fontsize=6.5, handlelength=2.0, borderaxespad=0.1, columnspacing=1.0)
    axes[-1].set_xlabel(f"time in the run (s): {TRACE_CLIP.removeprefix('e2_pose_')}, five targets")
    axes[-1].set_xlim(0, t[-1])
    _save(f, "delta_trace.pdf")


def e2(d: Inputs) -> None:
    """Figs.: each method's settled distance, predicted and measured; per target. Tables: in sim, on the arm, tests."""
    methods = list(METHODS)
    # -- predicted and measured, one row per method
    f, ax = plt.subplots(figsize=(COL, 2.05))
    for k, m in enumerate(methods):
        y = len(methods) - 1 - k
        st = d.round_stats(m)
        full = [s for s in st if int(s["runs"]) >= S.FULL_ROUND]
        enc, real = [float(s["enc"]) for s in full], [float(s["real"]) for s in full]
        plain, with_d = d.sim_summary(m, False)["distance_mm_median"], d.sim_summary(m, True)["distance_mm_median"]
        ax.plot([min(real), max(real)], [y - 0.13] * 2, color=INK, lw=0.8, zorder=1)
        ax.plot([min(enc), max(enc)], [y + 0.13] * 2, color=GREY_D, lw=0.8, zorder=1)
        ax.scatter(enc, [y + 0.13] * len(enc), s=14, marker="o", facecolor="white", edgecolor=GREY_D, lw=0.8,
                   zorder=3, label="arm, by its encoders" if k == 0 else None)
        ax.scatter(real, [y - 0.13] * len(real), s=14, marker="o", color=INK, zorder=3,
                   label="arm, by OptiTrack" if k == 0 else None)
        ax.scatter([plain], [y + 0.13], s=34, marker="|", color=GREY_D, lw=1.4, zorder=2,
                   label="plain sim (prediction)" if k == 0 else None)
        ax.scatter([with_d], [y - 0.13], s=34, marker="|", color=DARK, lw=1.6, zorder=2,
                   label="sim + Δ (prediction)" if k == 0 else None)
    ax.set_yticks(range(len(methods)), [METHODS[m] for m in reversed(methods)])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(15, 85)
    ax.set_ylim(-0.6, len(methods) - 0.4)
    ax.set_xlabel("settled distance from the target (mm): median over the test runs, one dot per round")
    ax.grid(axis="x", color="#ececec", lw=0.5)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncols=2, fontsize=6.5, handletextpad=0.3,
              columnspacing=1.2)
    _save(f, "e2_settled.pdf")

    # -- per target
    table = {m: E.per_target(d.scores, m) for m in methods}
    targets = sorted({r for t in table.values() for r in t})
    f, ax = plt.subplots(figsize=(COL, 1.9))
    for k, m in enumerate(methods):
        c, mk = STYLE[m]
        xs = [i + (k - 1.5) * 0.15 for i, r in enumerate(targets) if r in table[m]]
        ys = [table[m][r] for r in targets if r in table[m]]
        ax.scatter(xs, ys, s=16, marker=mk, color=c, edgecolor="white", lw=0.4, zorder=3, label=METHODS[m])
    for i in range(1, len(targets)):
        ax.axvline(i - 0.5, color="#f0f0f0", lw=0.5, zorder=0)
    ax.set_xticks(range(len(targets)), [r.removeprefix("test-") for r in targets])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("test target (rounds averaged; a missing mark: OptiTrack never saw the tip, or not run)")
    ax.set_ylabel("settled distance,\nOptiTrack (mm)")
    ax.set_ylim(0, 110)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=4, fontsize=6.5, handletextpad=0.1,
              columnspacing=0.8)
    _save(f, "e2_targets.pdf")

    # -- tables
    sim = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
           (r" & \multicolumn{3}{c}{plain sim} & \multicolumn{3}{c}{sim\,+\,$\Delta$} \\ "
            r"\cmidrule(lr){2-4}\cmidrule(l){5-7}"),
           r"policy & mm & deg & deg/s & mm & deg & deg/s \\", r"\midrule"]
    for m in methods:
        p, q = d.sim_summary(m, False), d.sim_summary(m, True)
        sim.append(f"{TEX[m]} & {p['distance_mm_median']:.0f} & {p['angle_deg_median']:.1f} & "
                   f"{p['speed_dps_median']:.1f} & {q['distance_mm_median']:.0f} & {q['angle_deg_median']:.1f} & "
                   f"{q['speed_dps_median']:.1f} \\\\")
    sim += [r"\bottomrule", r"\end{tabular}", ""]
    _write("e2_sim.tex", "\n".join(sim))

    arm = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
           r"method & session & runs & encoders & OptiTrack & spread \\", r"\midrule"]
    for m in methods:
        for k, s in enumerate(d.round_stats(m)):
            name = TEX[m] if k == 0 else ""
            session = str(s["session"]).replace("2026-12-08_e2", "Lab 1").replace("2026-12-09_e2c", "Lab 2b") \
                .replace("2026-12-09_e2", "Lab 2a")
            runs = f"{s['runs']}" if s["scored"] == s["runs"] else f"{s['runs']} ({s['scored']})"
            arm.append(f"{name} & {session} & {runs} & {s['enc']:.0f} & {s['real']:.0f} & {s['spread']:.0f} \\\\")
        if m != methods[-1]:
            arm.append(r"\addlinespace[2pt]")
    arm += [r"\bottomrule", r"\end{tabular}", ""]
    _write("e2_arm.tex", "\n".join(arm))

    pairs = [("nominal_delta", "nominal"), ("nominal_delta", "dr"), ("dr_delta", "dr"), ("dr_delta", "nominal"),
             ("dr", "nominal"), ("nominal_delta", "dr_delta")]
    cmp = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
           r"comparison ($a$ vs $b$) & targets & $a$ closer & mean $a$ / $b$ (mm) & $p$ \\", r"\midrule"]
    for a, b in pairs:
        c = E.compare(d.scores, a, b)
        cmp.append(f"{TEX[a]} vs {TEX[b]} & {len(c.targets)} & {c.a_better} & {c.mean_a_mm:.0f} / "
                   f"{c.mean_b_mm:.0f} & {c.p:.3f} \\\\")
        print(f"  {a} vs {b}: {len(c.targets)} targets, closer on {c.a_better}, {c.mean_a_mm:.1f} vs "
              f"{c.mean_b_mm:.1f} mm, p = {c.p:.3f}")
    cmp += [r"\bottomrule", r"\end{tabular}", ""]
    _write("e2_compare.tex", "\n".join(cmp))
    for m in methods:
        p, q = d.sim_summary(m, False), d.sim_summary(m, True)
        print(f"  {m:14s} plain {p['distance_mm_median']:.1f} mm {p['angle_deg_median']:.1f}° "
              f"{p['speed_dps_median']:.1f}°/s | +Δ {q['distance_mm_median']:.1f} mm {q['angle_deg_median']:.1f}° "
              f"{q['speed_dps_median']:.1f}°/s | arm {d.round_stats(m)}")


def data(d: Inputs) -> None:
    """Table: what each session recorded of each method, how long, and what it was used for; and the live loop's
    timing over every one of those runs. A stopped run (`*_stopped`) is not counted."""
    assert tuple(LABS) == E.SESSIONS
    rows, periods, rates = [], [], []
    for name, lab in LABS.items():
        session = recorder.data_root() / name
        groups: dict[tuple[str, str], list[float]] = {}
        for trial in sorted(p.name for p in session.iterdir() if p.name.startswith("e2_pose_")):
            meta = json.loads((session / trial / "meta.json").read_text())
            if trial.endswith("_stopped") or meta.get("dry_run") or meta["method"] not in METHODS:
                continue
            g = groups.setdefault((meta["method"], meta["split"]), [0, 0, 0.0])
            g[0] += 1
            g[1] += len(meta["targets"])
            g[2] += sum(t["end_s"] - t["start_s"] for t in meta["targets"]) / 60
            periods.append(meta["loop"]["period_ms_median"])
            rates.append(meta["loop"]["steps_per_s"])
        order = [(m, sp) for sp in ("train", "test") for m in METHODS]
        for key in sorted(groups, key=order.index):
            runs, targets, minutes = groups[key]
            rows.append((lab, *key, int(runs), int(targets), minutes))
    lines = [r"\begin{tabular}{@{}lllrrrl@{}}", r"\toprule",
             r"session & policy & split & runs & targets & min & used to \\", r"\midrule"]
    last = None
    for lab, m, split, runs, targets, minutes in rows:
        use = r"fit $\Delta$" if split == "train" else "evaluate"
        if last is not None and lab != last:
            lines.append(r"\addlinespace[2pt]")
        lines.append(f"{lab if lab != last else ''} & {TEX[m]} & {split} & {runs} & {targets} & {minutes:.1f} & {use} \\\\")
        last = lab
    total = sum(r[5] for r in rows)
    lines += [r"\midrule", f"all & & & {sum(r[3] for r in rows)} & {sum(r[4] for r in rows)} & {total:.0f} & \\\\",
              r"\bottomrule", r"\end{tabular}", ""]
    _write("data.tex", "\n".join(lines))
    print(f"  {sum(r[3] for r in rows)} runs, {total:.1f} min; loop period median of medians {np.median(periods):.2f} ms, "
          f"steps/s {min(rates):.1f}-{max(rates):.1f}")
    for r in rows:
        print("  ", r)


def photo(d: Inputs) -> None:
    """The arm in the lab, cropped from Lab 2's phone frame (the left of the deck's synced poster)."""
    from PIL import Image

    im = Image.open(PHOTO).convert("RGB")
    im.crop((0, 100, 608, 880)).save(FIGURES / "arm_lab.jpg", quality=92)
    im.crop((870, 370, 1170, 730)).save(FIGURES / "arm_window.jpg", quality=92)
    print("wrote report/figures/arm_lab.jpg, arm_window.jpg", flush=True)


ITEMS: dict[str, Callable[[Inputs], None]] = {"gap": gap, "trace": trace, "e2": e2, "data": data, "photo": photo}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", nargs="+", choices=list(ITEMS), help="default: everything")
    args = ap.parse_args(argv)
    _style()
    d = _inputs()
    for name in args.only or list(ITEMS):
        print(f"{name}:", flush=True)
        ITEMS[name](d)


if __name__ == "__main__":
    main()
