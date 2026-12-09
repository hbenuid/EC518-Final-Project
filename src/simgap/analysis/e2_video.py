"""A video of one E2 test target run by each of the four policies on the real arm, in a 2x2 grid (P8,
docs/experiments.md E2): M0 nominal and M1 DR on top, each fine-tuned with the delta model below.

    uv run python -m simgap.analysis.e2_video                                 # test-02, round 1, 2026-12-09_e2c
    uv run python -m simgap.analysis.e2_video --target test-09 --round 2

Each panel draws the arm where OptiTrack saw it: its joint angles as the delta model's clips read them
(`delta_data.clip`: misreads dropped, short gaps bridged, smoothed), a joint OptiTrack lost holding its last reading.
The run's target is the orange ball, its bars the orientation asked for. The panel gives how far OptiTrack's tip is
from the target, live, read as `e2_scores` reads it, and says so where OptiTrack did not see the tip. After the
hold, the video stays on the last frame with each run's settled distance, `e2_scores`' score of that one run.

The runs of a group are chained, so each starts where its policy's previous target left the arm, not at one shared
pose. Writes runs/e2/video_<session>_<target>_r<round>.mp4, 1920x1080 at the runs' own pace.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from simgap.analysis import e2_scores
from simgap.analysis.delta_video import _filled
from simgap.analysis.renders import INK, INK2, PLATE, _font
from simgap.methods import delta_data
from simgap.mocap import angles as A
from simgap.record import recorder
from simgap.sim import constants as C
from simgap.sim import scene, tasks, video

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "runs" / "e2"
PANELS = (("nominal", "Nominal"), ("dr", "DR"), ("nominal_delta", "Nominal + Δ"), ("dr_delta", "DR + Δ"))
W, H, GAP = 956, 536, 8           # a panel; two by two with GAP between make 1920x1080
FPS = 25
END_S = 3.0                       # the last frame is held this long, with the settled distances
TIP_SKEW_NS = 15_000_000          # an OptiTrack tip frame counts for a video frame within this of it
BACKGROUND = (252, 252, 252)


def _clock(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def caption(img: np.ndarray, title: str, tip_mm: float, t: float, total: float, settled_mm: float | None
            ) -> np.ndarray:
    """The policy's name, its tip's distance from the target (live) or, once the run is over, its settled distance;
    and the run's clock."""
    im = Image.fromarray(img).convert("RGBA")
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    f1, f2, f3 = _font("semibold", 28), _font("normal", 22), _font("normal", 18)
    if settled_mm is None:
        live = f"tip {tip_mm:3.0f} mm from the target" if np.isfinite(tip_mm) else "tip not seen by OptiTrack"
        w = max(d.textlength(title, font=f1), d.textlength("tip 000 mm from the target", font=f2))
        d.rounded_rectangle([14, 14, 14 + w + 28, 98], radius=10, fill=PLATE)
        d.text((28, 22), title, font=f1, fill=INK)
        d.text((28, 62), live, font=f2, fill=INK2)
    else:
        f4 = _font("semibold", 44)
        big = f"settled {settled_mm:.0f} mm" if np.isfinite(settled_mm) else "tip not seen"
        sub = "from the target, median of the last 2 s"
        w = max(d.textlength(title, font=f1), d.textlength(big, font=f4), d.textlength(sub, font=f3))
        d.rounded_rectangle([14, 14, 14 + w + 28, 160], radius=10, fill=PLATE)
        d.text((28, 22), title, font=f1, fill=INK)
        d.text((28, 62), big, font=f4, fill=INK)
        d.text((28, 124), sub, font=f3, fill=INK2)
    foot = f"{_clock(t)} / {_clock(total)}   arm: OptiTrack   orange: target"
    fw = d.textlength(foot, font=f3)
    d.rounded_rectangle([W - fw - 42, H - 46, W - 14, H - 14], radius=8, fill=PLATE)
    d.text((W - fw - 28, H - 41), foot, font=f3, fill=INK2)
    return np.array(Image.alpha_composite(im, over).convert("RGB"))


def track(session: Path, trial: str, scorer: e2_scores.Scorer, t_frames: np.ndarray
          ) -> tuple[np.ndarray, np.ndarray]:
    """The arm's joint angles at each frame, as OptiTrack saw them (C.DRIVEN + C.WRIST, URDF rad), and the tip's
    distance from the target (mm, NaN where OptiTrack did not see it)."""
    c = delta_data.clip(session, trial, scorer.registration, e2_scores.MOTIVE_SHIFT_NS)
    q = _filled(c["q_real"], c["q_enc"])
    q = np.column_stack([np.interp(t_frames, c["t_ns"], q[:, j]) for j in range(q.shape[1])])
    goal = np.array(json.loads((session / trial / "meta.json").read_text())["targets"][0]["pos"])
    tips, t_tip = scorer.tips(session, trial)
    k, gap = A._nearest(t_tip, t_frames)
    mm = 1e3 * np.linalg.norm(tips[k] - goal, axis=1)
    mm[gap > TIP_SKEW_NS] = np.nan
    return q, mm


def film(session: Path, target: str, rnd: int, out: Path) -> None:
    scorer = e2_scores.Scorer()
    trials = [f"e2_pose_{method}_{target}_r{rnd}" for method, _ in PANELS]
    for t in trials:
        if not recorder.done(session / t):
            raise SystemExit(f"{session.name}/{t}: no finished trial")
    metas = [json.loads((session / t / "meta.json").read_text())["targets"][0] for t in trials]
    hold = min(m["hold_s"] for m in metas)
    steps = np.arange(0, hold, 1 / FPS)
    tracks = [track(session, t, scorer, m["start_ns"] + (steps * 1e9).astype(np.int64))
              for t, m in zip(trials, metas, strict=True)]
    settled = [scorer.score(session, t).real_mm for t in trials]

    model = video.look_scene(tasks.POSE_VARIANT, True, W, H)
    d = mujoco.MjData(model)
    adr = [model.joint(C.ATTACHMENT_PREFIX + j).qposadr[0] for j in delta_data.JOINTS]
    mocap = int(model.body(scene.TARGET).mocapid[0])
    cam = video.camera(lookat=(0.0, 0.06, 0.29), distance=0.95, azimuth=135.0, elevation=-14.0)
    gap_v = np.full((H, GAP, 3), BACKGROUND, np.uint8)
    gap_h = np.full((GAP, 2 * W + GAP, 3), BACKGROUND, np.uint8)
    frames = []
    with mujoco.Renderer(model, H, W) as renderer:
        for k, t in enumerate(steps):
            shots = []
            for (_, title), m, (q, mm) in zip(PANELS, metas, tracks, strict=True):
                d.qpos[adr] = q[k]
                d.mocap_pos[mocap], d.mocap_quat[mocap] = m["pos"], m["quat"]
                mujoco.mj_forward(model, d)   # the lights too, which mj_kinematics leaves unplaced
                renderer.update_scene(d, camera=cam)
                shots.append((renderer.render().copy(), title, mm[k]))
            frames.append(_grid([caption(img, title, mm, t, hold, None) for img, title, mm in shots], gap_v, gap_h))
        last = [caption(img, title, mm, hold, hold, s) for (img, title, mm), s in zip(shots, settled, strict=True)]
    frames += [_grid(last, gap_v, gap_h)] * round(END_S * FPS)
    video.write_mp4(frames, out, fps=FPS)
    for (method, _), t, s in zip(PANELS, trials, settled, strict=True):
        print(f"{method:14s} {t:32s} settled {s:5.1f} mm")


def _grid(shots: list[np.ndarray], gap_v: np.ndarray, gap_h: np.ndarray) -> np.ndarray:
    top = np.concatenate([shots[0], gap_v, shots[1]], axis=1)
    bottom = np.concatenate([shots[2], gap_v, shots[3]], axis=1)
    return np.concatenate([top, gap_h, bottom], axis=0)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--session", default="2026-12-09_e2c", help="a session folder under data/")
    parser.add_argument("--target", default="test-02")
    parser.add_argument("--round", type=int, default=1, help="the trials' _r<round> in that session")
    args = parser.parse_args(argv)
    out = OUT / f"video_{args.session}_{args.target}_r{args.round}.mp4"
    film(recorder.data_root() / args.session, args.target, args.round, out)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
