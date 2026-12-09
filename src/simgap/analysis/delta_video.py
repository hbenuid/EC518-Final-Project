"""A video of the delta model at work (M3): a recorded run, the real arm where OptiTrack saw it, solid, with the run
replayed in sim as a ghost over it: on the left as the arm was told (the original sim, blue), on the right with Δ
(orange). Each side gives how far its ghost's tip is from the real arm's.

    uv run python -m simgap.analysis.delta_video --delta runs/delta_v1_s2/model_999.pt --trial e2_pose_dr_train-4_r2

Writes runs/delta/video_<model>_<trial>.mp4, at the run's own pace. The replays are `delta_view.rollout`'s. wrist_roll
is drawn still in all three arms, at its first reading: its drive slipped in Lab 1, and Δ leaves it alone. Where
OptiTrack lost a joint, the real arm holds its last reading. The targets are the run's, from its meta.json.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from simgap.analysis import delta_view
from simgap.analysis.renders import PLATE, _font
from simgap.methods import delta
from simgap.sim import scene, tasks, video

REPO = Path(__file__).resolve().parents[3]
SESSION = REPO / "data" / "2026-12-08_e2"
WIDTH, HEIGHT, FPS = 1600, 896, 25
SPREAD = 0.36                                   # m from the centre to each pair of arms, across the view
AZIMUTH = 135.0
GHOSTS = {"orig": (0.145, 0.490, 0.878), "delta": (0.957, 0.447, 0.188)}   # the figure's blue and orange
GHOST_ALPHA = 0.32
INK, INK2 = (11, 11, 11), (82, 81, 78)


def _across() -> np.ndarray:
    """The floor direction that runs left to right in the picture, for the camera's azimuth."""
    a = math.radians(AZIMUTH)
    return np.array([math.sin(a), -math.cos(a), 0.0])


def scene_model() -> mujoco.MjModel:
    """Four arms: the real one twice (left and right), the original sim's ghost on the left, Δ's on the right; and the
    target on each side."""
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    spec.option.timestep = delta.C.TIMESTEP
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.05], contype=0,
                            conaffinity=0)
    spec.worldbody.add_light(name="key", pos=[2, -2, 4], dir=[-0.45, 0.45, -0.77],
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.6, 0.6, 0.6], castshadow=True)
    spec.worldbody.add_light(name="fill", pos=[-2, 1.5, 3], dir=[0.55, -0.4, -0.73],
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.3, 0.3, 0.3], castshadow=False)
    across = _across()
    for name, side in (("real_l", -1), ("orig", -1), ("real_r", 1), ("delta", 1)):
        spec.attach(scene.arm(tasks.POSE_VARIANT), prefix=f"{name}/",
                    frame=spec.worldbody.add_frame(pos=(side * SPREAD * across).tolist()))
    for side in ("l", "r"):
        body = spec.worldbody.add_body(name=f"target_{side}", mocap=True)
        body.add_geom(name=f"target_{side}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.015, 0, 0],
                      rgba=[0.2, 0.7, 0.3, 0.6], contype=0, conaffinity=0)
        tasks.add_target_axes(body)
    video.dress(spec, WIDTH, HEIGHT, floor_repeat=60)
    for geom in spec.geoms:
        arm, _, link = geom.parent.name.partition("/")
        if arm in GHOSTS and link in video.LINK_COLOURS:
            geom.rgba = [*GHOSTS[arm], GHOST_ALPHA]
    return spec.compile()


def _filled(q: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """q with each NaN replaced by the column's last reading (its first, before any), or `fallback` if none."""
    out = q.copy()
    for c in range(q.shape[1]):
        ok = np.flatnonzero(np.isfinite(q[:, c]))
        if not len(ok):
            out[:, c] = fallback[:, c]
            continue
        idx = np.maximum.accumulate(np.where(np.isfinite(q[:, c]), np.arange(len(q)), ok[0]))
        out[:, c] = q[idx, c]
    return out


def _targets(trial: str, t_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The run's target at each step: position (in the arm's base frame) and quaternion (w, x, y, z)."""
    meta = json.loads((SESSION / trial / "meta.json").read_text())
    pos, quat = np.full((len(t_ns), 3), np.nan), np.tile([1.0, 0, 0, 0], (len(t_ns), 1))
    for tgt in meta["targets"]:
        a = tgt["start_ns"]
        on = (t_ns >= a) & (t_ns < a + tgt["hold_s"] * 1e9)
        pos[on], quat[on] = tgt["pos"], tgt["quat"]
    return pos, quat


def _caption(img: np.ndarray, texts: list[tuple[float, str, str]], time_s: float, total_s: float,
             trial: str) -> np.ndarray:
    """A plate per side (title, tip gap) and the run's clock at the bottom."""
    im = Image.fromarray(img).convert("RGBA")
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    f1, f2, f3 = _font("semibold", 30), _font("normal", 24), _font("normal", 22)
    for x0, title, sub in texts:
        x = int(x0 * WIDTH)
        w = max(d.textlength(title, font=f1), d.textlength(sub, font=f2))
        d.rounded_rectangle([x - w / 2 - 18, 20, x + w / 2 + 18, 112], radius=12, fill=PLATE)
        d.text((x - d.textlength(title, font=f1) / 2, 30), title, font=f1, fill=INK)
        d.text((x - d.textlength(sub, font=f2) / 2, 72), sub, font=f2, fill=INK2)
    clock = f"{trial}   {int(time_s // 60)}:{time_s % 60:05.2f} / {int(total_s // 60)}:{total_s % 60:05.2f}   " \
            "solid: the real arm (OptiTrack)   green: the target"
    w = d.textlength(clock, font=f3)
    d.rounded_rectangle([WIDTH / 2 - w / 2 - 14, HEIGHT - 58, WIDTH / 2 + w / 2 + 14, HEIGHT - 18], radius=10,
                        fill=PLATE)
    d.text((WIDTH / 2 - w / 2, HEIGHT - 52), clock, font=f3, fill=INK2)
    return np.array(Image.alpha_composite(im, over).convert("RGB"))


def film(trial: str, policy: Path, out: Path, clips: Path = delta.CLIPS) -> None:
    clip = delta_view.load_clip(clips, trial)
    q_orig, _ = delta_view.rollout(clip, None)
    q_delta, _ = delta_view.rollout(clip, policy)
    q_real = _filled(clip["q_real"], clip["q_enc"])
    roll = delta.JOINTS.index("wrist_roll")
    for q in (q_real, q_orig, q_delta):
        q[:, roll] = clip["q_enc"][0, roll]
    target_pos, target_quat = _targets(trial, clip["t_ns"])

    m = scene_model()
    d = mujoco.MjData(m)
    adr = {arm: [m.joint(f"{arm}/{j}").qposadr[0] for j in delta.JOINTS] for arm in ("real_l", "real_r", "orig", "delta")}
    tip = {arm: m.site(f"{arm}/{scene.TIP_SITE}").id for arm in adr}
    mocap = {s: int(m.body(f"target_{s}").mocapid[0]) for s in ("l", "r")}
    offset = {s: sign * SPREAD * _across() for s, sign in (("l", -1), ("r", 1))}
    cam = video.camera(lookat=(0.0, 0.0, 0.3), distance=1.5, azimuth=AZIMUTH, elevation=-12.0)
    every = round(1 / FPS / delta.C.POLICY_DT)
    total = (clip["t_ns"][-1] - clip["t_ns"][0]) / 1e9
    frames = []
    with mujoco.Renderer(m, HEIGHT, WIDTH) as renderer:
        for k in range(0, len(q_real), every):
            for arm, q in (("real_l", q_real), ("real_r", q_real), ("orig", q_orig), ("delta", q_delta)):
                d.qpos[adr[arm]] = q[k]
            for s in ("l", "r"):
                shown = np.isfinite(target_pos[k]).all()
                d.mocap_pos[mocap[s]] = (target_pos[k] if shown else np.array([0, 0, -1.0])) + offset[s]
                d.mocap_quat[mocap[s]] = target_quat[k]
            mujoco.mj_forward(m, d)   # the lights too, which mj_kinematics leaves unplaced
            gap = {s: 1e3 * np.linalg.norm(d.site_xpos[tip[g]] - d.site_xpos[tip[r]])
                   for s, g, r in (("l", "orig", "real_l"), ("r", "delta", "real_r"))}
            renderer.update_scene(d, camera=cam)
            frame = _caption(renderer.render().copy(), [
                (0.27, "Original sim (blue)", f"tip {gap['l']:3.0f} mm from the real arm's"),
                (0.73, "Sim + delta model (orange)", f"tip {gap['r']:3.0f} mm from the real arm's"),
            ], (clip["t_ns"][k] - clip["t_ns"][0]) / 1e9, total, trial)
            frames.append(frame)
    video.write_mp4(frames, out, fps=FPS)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--delta", required=True, type=Path)
    parser.add_argument("--trial", default="e2_pose_dr_train-4_r2")
    parser.add_argument("--clips", type=Path, default=delta.CLIPS)
    args = parser.parse_args(argv)
    out = delta_view.OUT / f"video_{args.delta.parent.name}_{args.trial}.mp4"
    film(args.trial, args.delta, out, args.clips)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
