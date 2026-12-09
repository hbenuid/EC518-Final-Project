"""The delta model at work (M3, docs/methods.md): a recorded run replayed in sim twice, as the arm was told (the
original sim) and with Δ added, beside where OptiTrack saw the arm.

    uv run python -m simgap.analysis.delta_view --delta runs/delta_v1_s1/model_999.pt --trial e2_pose_dr_train-4_r2
    uv run python -m simgap.analysis.delta_view --delta runs/delta_v1_s*/model_999.pt    # every clip, every model

Each replay starts where OptiTrack put the arm at the run's first step and plays the whole run open loop: every physics
step the servo gets what the board was told (the clips' `ctrl`), plus, in the second, Δ, worked out every 20 ms from
the sim's own state as in the DeltaAction env, with its mean action (no exploration). wrist_roll follows its commands in
both. The model is the DeltaAction env's: the task's scene with the dashboard's ranges.

With --trial: a figure per model, runs/delta/view_<model>_<trial>.png: each corrected joint's angle, and each sim's
distance from OptiTrack. Without: the RMS of each sim from OptiTrack per joint, over every clip.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import torch

from simgap.methods import delta
from simgap.methods.finetune import FrozenDelta
from simgap.sim import constants as C
from simgap.sim import scene, tasks

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "runs" / "delta"
P = C.ATTACHMENT_PREFIX
CORR = [delta.JOINTS.index(j) for j in delta.DELTA_JOINTS]
# Colours: the reference palette's first two categorical slots for the two sims, a near-black ink for OptiTrack.
REAL, ORIGINAL, WITH_DELTA = "#333333", "#257de0", "#f47230"


def _model() -> mujoco.MjModel:
    spec = tasks._base_scene()
    spec.attach(scene.arm(tasks.POSE_VARIANT, ranges=tasks.dash_ranges()), prefix=P, frame=spec.worldbody.add_frame())
    return spec.compile()


def load_clip(clips: Path, name: str) -> dict[str, np.ndarray]:
    with np.load(clips) as f:
        names = [str(n) for n in f["names"]]
        i = names.index(name)
        a, b = int(f["starts"][i]), int(f["starts"][i + 1])
        return {k: f[k][a:b] for k in ("t_ns", "q_real", "qd_real", "q_enc", "ctrl")}


def rollout(clip: dict[str, np.ndarray], policy: Path | None) -> tuple[np.ndarray, np.ndarray]:
    """The run replayed open loop from OptiTrack's first state: the joints' angles at every step (rows, 6), and the
    Δ applied over each (rows, 6; 0 without a policy)."""
    m = _model()
    d = mujoco.MjData(m)
    qadr = [m.joint(P + j).qposadr[0] for j in delta.JOINTS]
    dadr = [m.joint(P + j).dofadr[0] for j in delta.JOINTS]
    act = [m.actuator(P + j).id for j in delta.JOINTS]
    ok = np.isfinite(clip["q_real"][0]) & np.isfinite(clip["qd_real"][0])
    d.qpos[qadr] = np.where(ok, clip["q_real"][0], clip["q_enc"][0])
    d.qvel[dadr] = np.where(ok, clip["qd_real"][0], 0.0)
    d.ctrl[act] = clip["ctrl"][0, 0]
    mujoco.mj_forward(m, d)
    actor = None if policy is None else FrozenDelta(policy)
    rows = len(clip["ctrl"])
    q, applied = np.zeros((rows, 6)), np.zeros((rows, 6))
    q[0] = d.qpos[qadr]
    last = torch.zeros(1, len(CORR))
    for k in range(rows - 1):
        dq = np.zeros(6)
        if actor is not None:
            obs = np.concatenate([d.qpos[qadr][CORR], d.qvel[dadr][CORR], clip["ctrl"][k, 0, CORR]])
            with torch.no_grad():
                last = actor(torch.cat([torch.as_tensor(obs, dtype=torch.float32)[None], last], dim=-1))
            dq[CORR] = delta.DELTA_SCALE * last[0].clamp(-1.0, 1.0).numpy()
        applied[k] = dq
        for s in range(clip["ctrl"].shape[1]):
            d.ctrl[act] = clip["ctrl"][k, s] + dq
            mujoco.mj_step(m, d)
        q[k + 1] = d.qpos[qadr]
    return q, applied


def rms(q: np.ndarray, real: np.ndarray) -> np.ndarray:
    """RMS of sim minus OptiTrack per corrected joint, deg, where OptiTrack saw it."""
    e = np.degrees(q[:, CORR] - real[:, CORR])
    return np.sqrt(np.nanmean(e**2, axis=0))


def figure(clip: dict[str, np.ndarray], trial: str, policy: Path, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q0, _ = rollout(clip, None)
    q1, applied = rollout(clip, policy)
    t = (clip["t_ns"] - clip["t_ns"][0]) / 1e9
    real = clip["q_real"]
    fig, axes = plt.subplots(len(CORR), 2, figsize=(13, 2.1 * len(CORR) + 1.2), sharex=True,
                             gridspec_kw={"width_ratios": [1.15, 1]})
    for row, (i, joint) in enumerate(zip(CORR, delta.DELTA_JOINTS, strict=True)):
        ang, err = axes[row, 0], axes[row, 1]
        ang.plot(t, np.degrees(real[:, i]), color=REAL, lw=1.6, label="OptiTrack (the real arm)")
        ang.plot(t, np.degrees(q0[:, i]), color=ORIGINAL, lw=1.2, label="original sim")
        ang.plot(t, np.degrees(q1[:, i]), color=WITH_DELTA, lw=1.2, label="sim + Δ")
        ang.set_ylabel(f"{joint}\n(deg)", fontsize=9)
        e0, e1 = np.degrees(q0[:, i] - real[:, i]), np.degrees(q1[:, i] - real[:, i])
        err.axhline(0.0, color=REAL, lw=1.2)
        err.plot(t, e0, color=ORIGINAL, lw=1.2)
        err.plot(t, e1, color=WITH_DELTA, lw=1.2)
        err.plot(t, np.degrees(applied[:, i]), color=WITH_DELTA, lw=0.9, ls=":", label="Δ applied")
        r0, r1 = np.sqrt(np.nanmean(e0**2)), np.sqrt(np.nanmean(e1**2))
        err.text(0.01, 0.95, f"RMS: original {r0:.1f}°, with Δ {r1:.1f}°", transform=err.transAxes, fontsize=8.5,
                 va="top", color="#191919", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1})
        err.set_ylabel("sim − OptiTrack\n(deg)", fontsize=9)
        for ax in (ang, err):
            ax.grid(color="#e6e6e6", lw=0.6)
            ax.tick_params(labelsize=8, colors="#666666")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#bbbbbb")
    axes[-1, 0].set_xlabel("time in the run (s)", fontsize=9)
    axes[-1, 1].set_xlabel("time in the run (s)", fontsize=9)
    handles = axes[0, 0].get_legend_handles_labels()[0] + axes[0, 1].get_legend_handles_labels()[0][-1:]
    labels = axes[0, 0].get_legend_handles_labels()[1] + ["Δ applied"]
    fig.suptitle(f"{trial}: the run replayed in sim, as told and with the delta model ({policy.parent.name})",
                 y=0.995, fontsize=11)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.968), ncol=4, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def _scores(clips: Path, name: str, policies: list[Path]) -> list[np.ndarray]:
    clip = load_clip(clips, name)
    return [rms(rollout(clip, p)[0], clip["q_real"]) for p in [None, *policies]]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--delta", nargs="+", type=Path, required=True, help="delta model checkpoints")
    parser.add_argument("--trial", help="a figure for this clip; without, RMS over every clip")
    parser.add_argument("--clips", type=Path, default=delta.CLIPS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if args.trial:
        clip = load_clip(args.clips, args.trial)
        for p in args.delta:
            out = OUT / f"view_{p.parent.name}_{args.trial}.png"
            figure(clip, args.trial, p, out)
            print(f"-> {out}")
        return
    with np.load(args.clips) as f:
        names = [str(n) for n in f["names"]]
    with ProcessPoolExecutor(args.workers) as pool:
        scores = list(pool.map(_scores, [args.clips] * len(names), names, [args.delta] * len(names)))
    print(f"RMS of sim minus OptiTrack over {len(names)} runs, deg (mean over runs):")
    print(f"{'':28s}" + "".join(f"{j:>15s}" for j in delta.DELTA_JOINTS) + f"{'mean':>8s}")
    for k, label in enumerate(["original sim", *[f"with {p.parent.name}" for p in args.delta]]):
        r = np.mean([s[k] for s in scores], axis=0)
        print(f"{label:28s}" + "".join(f"{x:15.2f}" for x in r) + f"{r.mean():8.2f}")


if __name__ == "__main__":
    main()
