"""A video of policies side by side on the same targets, in the sim with the delta model in the loop: the sim's guess
at the real arm (P7, M3 in docs/methods.md).

    uv run python -m simgap.analysis.finetune_video --delta runs/delta_v1_s2/model_999.pt \\
        --panel "M0 nominal=runs/posedash_v4b_s2/model_799.pt" \\
        --panel "nominal fine-tuned with Δ=runs/posedash_v4b_delta_s0/model_1199.pt" \\
        --panel "M1 DR=runs/posedash_v4b_dr_s0/model_799.pt" \\
        --panel "DR fine-tuned with Δ (M3)=runs/posedash_v4b_dr_delta_s0/model_1199.pt"

Every panel runs its policy's mean action in ArmReachPoseDash-Delta (nominal, Δ added after the ramp, the policy seeing
the encoders' reading), each target held DASH_RESAMPLE's longest (14 s, as `evaluate` scores), from the same seed, so
the same targets come at the same times. A policy trained to decide every 0.1 s does so here too. Each panel gives how
far the real tip (the sim's own, not what the policy sees) is from the target, live. Two or four panels: a row, or two
rows of two, each with the wiggle (the joints' mean speed over the last second) as a number and a bar. Writes
runs/delta/video_<name>_seed<seed>.mp4.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from simgap.analysis.renders import INK, INK2, PLATE, _font
from simgap.sim import constants as C
from simgap.sim import evaluate, scene, tasks, video

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "runs" / "delta"
ENV = "ArmReachPoseDash10-Delta"
FPS = 25


def film(checkpoint: Path, delta_policy: Path, *, seconds: float, hold: float, seed: int, width: int, height: int
         ) -> tuple[list[np.ndarray], list[tuple[float, float, float]]]:
    """The policy's frames at FPS, and at each the real tip's distance (mm) and angle (deg) from the target, and the
    wiggle: the arm's joints' mean speed (deg/s) over the second before, as `evaluate` measures it."""
    from mujoco_playground._src.rl.rsl_rl import checkpoint as checkpoints

    torch.manual_seed(seed)
    policy_env, every = tasks.decide_every(ENV)
    wrapped, ppo = evaluate.runner(policy_env, 1, "cpu", resample=(hold, hold), episode_seconds=seconds + 1.0,
                                   delta_policy=str(delta_policy))
    ppo.load(checkpoints.read_checkpoint(str(checkpoint)), map_location="cpu")
    policy = ppo.get_inference_policy(device="cpu")
    sim = wrapped.unwrapped.device_layer.sim
    model = video.look_scene(tasks.POSE_VARIANT, True, width, height)
    d = mujoco.MjData(model)
    copy = video._Copier(sim.mj_model, model)
    tip = model.site(C.ATTACHMENT_PREFIX + scene.TIP_SITE).id
    target = int(model.body(scene.TARGET).mocapid[0])
    cam = video.camera(lookat=(0.02, 0.0, 0.3), distance=1.3)
    skip = round(1 / FPS / C.POLICY_DT)
    m = sim.mj_model
    arm = [i for i in range(m.nu) if "jaw" not in m.joint(int(m.actuator_trnid[i, 0])).name]
    dofs = torch.tensor([int(m.jnt_dofadr[int(m.actuator_trnid[i, 0])]) for i in arm])
    window = round(1.0 / C.POLICY_DT)
    frames, gaps, speeds = [], [], []
    target_mat = np.zeros(9)
    with mujoco.Renderer(model, height, width) as renderer, torch.inference_mode():
        obs, _ = wrapped.reset()
        for step in range(round(seconds / C.POLICY_DT)):
            if step % every == 0:
                action = policy(obs)
            obs, _, _, _ = wrapped.step(action)
            speeds.append(float(torch.rad2deg(sim.data.qvel[0, dofs].abs()).mean()))
            if step % skip:
                continue
            copy(sim.data, d)
            mujoco.mj_forward(model, d)
            mujoco.mju_quat2Mat(target_mat, d.mocap_quat[target])
            r = d.site_xmat[tip].reshape(3, 3).T @ target_mat.reshape(3, 3)
            angle = math.degrees(math.acos(float(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0))))
            gaps.append((1e3 * float(np.linalg.norm(d.site_xpos[tip] - d.mocap_pos[target])), angle,
                         float(np.mean(speeds[-window:]))))
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render().copy())
    wrapped.close()
    return frames, gaps


WIGGLE_FULL = 10.0   # deg/s at which the wiggle bar is full


def caption(img: np.ndarray, title: str, gap: tuple[float, float, float], t: float) -> np.ndarray:
    """The title, the tip's distance and angle from the target, and the wiggle as a number and a bar."""
    im = Image.fromarray(img).convert("RGBA")
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    f1, f2 = _font("semibold", 26), _font("normal", 21)
    sub = f"tip {gap[0]:3.0f} mm, {gap[1]:4.1f}° from the target   {int(t // 60)}:{t % 60:04.1f}"
    wig = f"wiggle {gap[2]:4.1f} °/s"
    w = max(d.textlength(title, font=f1), d.textlength(sub, font=f2))
    d.rounded_rectangle([14, 14, 14 + w + 28, 128], radius=10, fill=PLATE)
    d.text((28, 22), title, font=f1, fill=INK)
    d.text((28, 56), sub, font=f2, fill=INK2)
    d.text((28, 90), wig, font=f2, fill=INK)
    x0, x1 = 28 + d.textlength("wiggle 00.0 °/s", font=f2) + 14, 14 + w + 14
    d.rounded_rectangle([x0, 97, x1, 113], radius=4, fill=(222, 222, 222, 255))
    fill = x0 + (x1 - x0) * min(gap[2] / WIGGLE_FULL, 1.0)
    if fill > x0 + 2:
        d.rounded_rectangle([x0, 97, fill, 113], radius=4, fill=(82, 81, 78, 255))
    return np.array(Image.alpha_composite(im, over).convert("RGB"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--delta", required=True, type=Path)
    parser.add_argument("--panel", action="append", required=True, help='"title=checkpoint", 2 or 4 of them')
    parser.add_argument("--seconds", type=float, default=42.0)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--name", default="finetune", help="the video is runs/delta/video_<name>_seed<seed>.mp4")
    args = parser.parse_args(argv)
    panels = [p.rsplit("=", 1) for p in args.panel]
    if len(panels) not in (2, 4):
        raise SystemExit("give 2 or 4 panels")
    w, h = 960, 544
    hold = tasks.DASH_RESAMPLE[1]
    filmed = [film(Path(ck), args.delta, seconds=args.seconds, hold=hold, seed=args.seed, width=w, height=h)
              for _, ck in panels]
    gap_v, gap_h = np.full((h, 6, 3), 252, np.uint8), np.full((6, 2 * w + 6, 3), 252, np.uint8)
    frames = []
    for k in range(min(len(f) for f, _ in filmed)):
        shots = [caption(f[k], title, g[k], k / FPS) for (title, _), (f, g) in zip(panels, filmed, strict=True)]
        rows = [np.concatenate([shots[i], gap_v, shots[i + 1]], axis=1) for i in range(0, len(shots), 2)]
        frames.append(rows[0] if len(rows) == 1 else np.concatenate([rows[0], gap_h, rows[1]], axis=0))
    out = OUT / f"video_{args.name}_seed{args.seed}.mp4"
    video.write_mp4(frames, out, fps=FPS)
    for (title, _), (_, g) in zip(panels, filmed, strict=True):
        settled = [x for k, x in enumerate(g) if (k / FPS) % hold > hold - 2.0]   # the last 2 s of each hold
        print(f"{title:40s} settled (median, last 2 s of each hold): {np.median([x[0] for x in settled]):5.1f} mm, "
              f"{np.median([x[1] for x in settled]):4.1f} deg, wiggle {np.median([x[2] for x in settled]):4.1f} deg/s")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
