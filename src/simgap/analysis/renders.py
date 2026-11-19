"""Videos and stills of the trained policies, for slides (docs/sim.md, "Filming a policy").

    MUJOCO_GL=egl uv run python -m simgap.analysis.renders                    # every shot, into runs/presentation/
    MUJOCO_GL=egl uv run python -m simgap.analysis.renders --only comparison parallel --runs runs

Shots (each an MP4 + looping GIF and/or 1920 x 1080 PNGs):
- `pose`: ArmReachPose v3 reaching 4 targets, with a still at the end of each.
- `reach3`: ArmReach3 reaching 4 targets.
- `comparison`: the three ArmReachPose reward designs side by side, on the same targets.
- `parallel`: 25 arms, each chasing its own target, as training runs thousands at once.
- `range`: one arm, four reaches overlaid, the earlier ones ghosted.
- `closeup`: the gripper on its target, close up, from two sides.

Each rolls a policy out with its mean action in the task's nominal sim on the CPU, and renders with C MuJoCo
offscreen in `simgap.sim.video`'s look.
"""

import argparse
from collections.abc import Callable
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from simgap.sim import constants as C
from simgap.sim import evaluate, scene, tasks, video

# The policies filmed, relative to --runs.
POSE = {"v1": "pose_s0/model_2999.pt", "v2": "pose2_s0/model_2999.pt", "v3": "pose3_sym_s0/model_2999.pt"}
REACH3 = "reach3_s0/model_1499.pt"
INK, INK2, PLATE = (11, 11, 11), (82, 81, 78), (252, 252, 251, 225)
NAMES = list(C.JOINTS) + list(C.MIMIC)  # every joint of the "all" arm


def rollout(env_id: str, checkpoint: Path, seconds: float, hold: float, on_step, nworld: int = 1, seed: int = 0):
    """Run the policy's mean action, each target held `hold` s; call on_step(k, sim) after every control step."""
    from mujoco_playground._src.rl.rsl_rl import checkpoint as checkpoints

    torch.manual_seed(seed)
    wrapped, ppo = evaluate.runner(env_id, nworld, "cpu", resample=(hold, hold), episode_seconds=seconds + 1.0)
    ppo.load(checkpoints.read_checkpoint(str(checkpoint)), map_location="cpu")
    policy = ppo.get_inference_policy(device="cpu")
    sim = wrapped.unwrapped.device_layer.sim
    obs, _ = wrapped.reset()
    with torch.inference_mode():
        for k in range(round(seconds * video.FPS)):
            obs, _, _, _ = wrapped.step(policy(obs))
            on_step(k, sim)
    wrapped.close()


def _font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    path = font_manager.findfont(font_manager.FontProperties(family=["Noto Sans", "DejaVu Sans"], weight=weight))
    return ImageFont.truetype(path, size)


def label(img: np.ndarray, title: str, subtitle: str = "", size: int = 28) -> np.ndarray:
    """A title (and subtitle) in the top-left corner, in ink on a soft white plate."""
    im = Image.fromarray(img).convert("RGBA")
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    f1, f2 = _font("semibold", size), _font("normal", int(size * 0.72))
    w = max(d.textlength(title, font=f1), d.textlength(subtitle, font=f2) if subtitle else 0)
    h = size * 1.35 + (size * 1.05 if subtitle else 0)
    pad = int(size * 0.55)
    d.rounded_rectangle([pad, pad, pad + w + 2 * pad, pad + h + pad], radius=int(size * 0.35), fill=PLATE)
    d.text((2 * pad, int(1.25 * pad)), title, font=f1, fill=INK)
    if subtitle:
        d.text((2 * pad, int(1.25 * pad + size * 1.35)), subtitle, font=f2, fill=INK2)
    return np.array(Image.alpha_composite(im, over).convert("RGB"))


def multi_scene(positions, width: int, height: int, alpha=None) -> mujoco.MjModel:
    """One "all" arm (prefix `w<i>/`) and one target per floor position, in the video look. alpha: per-arm opacity."""
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    spec.option.timestep = C.TIMESTEP  # as the arm's own spec, so attaching it raises no option conflict
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.05], contype=0,
                            conaffinity=0)
    spec.worldbody.add_light(name="key", pos=[2, -2, 4], dir=[-0.45, 0.45, -0.77],
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.6, 0.6, 0.6], castshadow=True)
    spec.worldbody.add_light(name="fill", pos=[-2, 1.5, 3], dir=[0.55, -0.4, -0.73],
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.3, 0.3, 0.3], castshadow=False)
    for i, (x, y) in enumerate(positions):
        spec.attach(scene.arm(tasks.POSE_VARIANT), prefix=f"w{i}/", frame=spec.worldbody.add_frame(pos=[x, y, 0]))
        body = spec.worldbody.add_body(name=f"w{i}/target", mocap=True)
        body.add_geom(name=f"w{i}/target", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.015, 0, 0],
                      rgba=[0.95, 0.45, 0.1, 0.5], contype=0, conaffinity=0)
        tasks.add_target_axes(body)
    video.dress(spec, width, height, floor_repeat=60)
    if alpha is not None:
        for geom in spec.geoms:
            world, _, link = geom.parent.name.partition("/")
            if link in video.LINK_COLOURS:
                geom.rgba = [*video.LINK_COLOURS[link][:3], alpha[int(world[1:])]]
    return spec.compile()


def put(model, d, i, qpos, mocap_pos, mocap_quat, src, offset=(0.0, 0.0)) -> None:
    """Arm i of a multi scene takes one env world's joints and target. The env's target is relative to its arm's base,
    so it moves with the arm's `offset` on the floor."""
    for name in NAMES:
        d.qpos[model.joint(f"w{i}/{name}").qposadr[0]] = float(qpos[src.joint(f"arm/{name}").qposadr[0]])
    m_src, m_dst = int(src.body("target").mocapid[0]), int(model.body(f"w{i}/target").mocapid[0])
    d.mocap_pos[m_dst] = mocap_pos[m_src].cpu().numpy() + np.array([offset[0], offset[1], 0.0])
    d.mocap_quat[m_dst] = mocap_quat[m_src].cpu().numpy()


def _write(frames, out: Path, name: str, gif_width: int = 800, stills=()) -> None:
    mp4 = out / f"{name}.mp4"
    video.write_mp4(frames, mp4)
    video.write_gif(mp4, mp4.with_suffix(".gif"), width=gif_width)
    for t in stills:
        imageio.imwrite(out / f"{name}_{t:g}s.png", frames[min(round(t * video.FPS), len(frames) - 1)])
    print("wrote", mp4, "and its GIF" + (f" and {len(stills)} stills" if stills else ""), flush=True)


# ---- the shots ----------------------------------------------------------------------------------------------------------


def pose(runs: Path, out: Path) -> None:
    frames = video.film("ArmReachPose", runs / POSE["v3"], seconds=16.0, hold=4.0, width=1920, height=1080)
    _write(frames, out, "video_pose_reach", stills=(3.8, 7.8, 11.8, 15.8))


def reach3(runs: Path, out: Path) -> None:
    frames = video.film("ArmReach3", runs / REACH3, seconds=12.0, hold=3.0, width=1920, height=1080)
    _write(frames, out, "video_reach3", stills=(2.8, 5.8))


def comparison(runs: Path, out: Path) -> None:
    w, h = 640, 720
    cam = video.camera(lookat=(0.02, 0.0, 0.3), distance=1.3)
    panels = [video.film("ArmReachPose", runs / POSE[v], seconds=12.0, hold=4.0, seed=3, width=w, height=h, cam=cam)
              for v in ("v1", "v2", "v3")]
    titles = [("v1", "right place, wrong angle"), ("v2", "right angle, wrong place"), ("v3", "right place and angle")]
    gap = np.full((h, 6, 3), 252, np.uint8)
    frames = []
    for k in range(len(panels[0])):
        row = [label(p[k], t, s) for p, (t, s) in zip(panels, titles, strict=True)]
        frames.append(np.concatenate([row[0], gap, row[1], gap, row[2]], axis=1))
    _write(frames, out, "video_pose_v1_v2_v3", gif_width=1200, stills=(3.8, 7.8, 11.8))


def parallel(runs: Path, out: Path) -> None:
    side, spacing, w, h = 5, 0.95, 1920, 1080
    positions = [((i % side - (side - 1) / 2) * spacing, (i // side - (side - 1) / 2) * spacing) for i in range(side**2)]
    model = multi_scene(positions, w, h)
    d = mujoco.MjData(model)
    cam = video.camera(lookat=(0.0, 0.0, 0.15), distance=4.9, azimuth=135.0, elevation=-30.0)
    frames = []
    with mujoco.Renderer(model, h, w) as r:
        def on_step(k, sim):
            for i, offset in enumerate(positions):
                put(model, d, i, sim.data.qpos[i], sim.data.mocap_pos[i], sim.data.mocap_quat[i], sim.mj_model, offset)
            mujoco.mj_forward(model, d)
            r.update_scene(d, camera=cam)
            frames.append(r.render().copy())

        rollout("ArmReachPose", runs / POSE["v3"], 8.0, 4.0, on_step, nworld=len(positions), seed=1)
    imageio.imwrite(out / "still_parallel_worlds.png", frames[round(3.8 * video.FPS)])
    _write(frames, out, "video_parallel_worlds", gif_width=960)


def range_of_motion(runs: Path, out: Path) -> None:
    hold, n = 3.0, 4
    steps = [round((j + 1) * hold * video.FPS) - 2 for j in range(n)]  # the end of each hold
    snaps = {}

    def on_step(k, sim):
        if k in steps:
            snaps[k] = (sim.data.qpos[0].clone(), sim.data.mocap_pos[0].clone(), sim.data.mocap_quat[0].clone(),
                        sim.mj_model)

    rollout("ArmReachPose", runs / POSE["v3"], n * hold, hold, on_step, seed=7)
    model = multi_scene([(0.0, 0.0)] * n, 1920, 1080, alpha=[0.22] * (n - 1) + [1.0])
    d = mujoco.MjData(model)
    for i, k in enumerate(steps):
        put(model, d, i, *snaps[k])
    mujoco.mj_forward(model, d)
    with mujoco.Renderer(model, 1080, 1920) as r:
        for name, azimuth in (("a", 125.0), ("b", 200.0)):
            r.update_scene(d, camera=video.camera(lookat=(0.05, 0.0, 0.3), distance=1.05, azimuth=azimuth,
                                                  elevation=-15.0))
            imageio.imwrite(out / f"still_range_of_motion_{name}.png", r.render())
    print("wrote", out / "still_range_of_motion_[ab].png", flush=True)


def closeup(runs: Path, out: Path) -> None:
    model = video.look_scene(tasks.POSE_VARIANT, True, 1920, 1080)
    d = mujoco.MjData(model)
    keep = [round(t * video.FPS) for t in (3.9, 7.9, 11.9)]
    state = {}

    def on_step(k, sim):
        if k not in keep:
            return
        state.setdefault("copy", video._Copier(sim.mj_model, model))(sim.data, d)
        mujoco.mj_forward(model, d)
        target = d.mocap_pos[int(model.body(scene.TARGET).mocapid[0])].copy()
        with mujoco.Renderer(model, 1080, 1920) as r:
            for name, azimuth in (("a", 120.0), ("b", 210.0)):
                r.update_scene(d, camera=video.camera(lookat=tuple(target), distance=0.34, azimuth=azimuth,
                                                      elevation=-12.0))
                imageio.imwrite(out / f"still_gripper_closeup_{keep.index(k) + 1}{name}.png", r.render())

    rollout("ArmReachPose", runs / POSE["v3"], 12.0, 4.0, on_step, seed=11)
    print("wrote", out / "still_gripper_closeup_*.png", flush=True)


SHOTS: dict[str, tuple[Callable[[Path, Path], None], list[str]]] = {  # name -> (shot, the checkpoints it needs)
    "pose": (pose, [POSE["v3"]]), "reach3": (reach3, [REACH3]), "comparison": (comparison, list(POSE.values())),
    "parallel": (parallel, [POSE["v3"]]), "range": (range_of_motion, [POSE["v3"]]), "closeup": (closeup, [POSE["v3"]]),
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render the policies' videos and stills for slides (MUJOCO_GL=egl).")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="the training runs (default: runs)")
    parser.add_argument("--out", type=Path, default=Path("runs/presentation"), help="where the files go")
    parser.add_argument("--only", nargs="+", choices=list(SHOTS), help="just these shots")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.only or list(SHOTS):
        shot, needs = SHOTS[name]
        missing = [c for c in needs if not (args.runs / c).exists()]
        if missing:
            print(f"skipped {name}: missing {', '.join(missing)} under {args.runs}", flush=True)
            continue
        shot(args.runs, args.out)


if __name__ == "__main__":
    main()
