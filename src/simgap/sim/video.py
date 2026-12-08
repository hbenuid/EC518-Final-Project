"""Film a trained reach policy offscreen, to an MP4 and optionally a looping GIF (docs/sim.md, "Filming a policy").

    MUJOCO_GL=egl uv run python -m simgap.sim.video --env=ArmReachPose runs/pose3_ft_s0/model_4498.pt \
        --out runs/videos/pose.mp4 --gif

The task runs on the CPU in one world, with the policy's mean action and each target held `--hold` s, for
`--seconds`. Every control step (50 Hz), the world's joint angles and target are copied into a scene built for
looks: `scene.world`'s two lights and shadows, a light gradient sky, and for `ArmReachPose` the target's
orientation bars. That scene is rendered with C MuJoCo. `--still T` also saves the frame at T s as a PNG.
"""

import argparse
import subprocess
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg
import mujoco
import numpy as np
import torch
from numpy.typing import ArrayLike

from simgap.sim import constants as C
from simgap.sim import evaluate, scene, tasks

FPS = round(1 / C.POLICY_DT)  # one frame per control step

# Link colours for the look scene: light printed-plastic links and charcoal joint housings, so the orange target and
# the blue roll bar stand out. For looks only; the URDF's meshes are all one grey.
LIGHT, DARK = [0.86, 0.86, 0.84, 1.0], [0.24, 0.25, 0.27, 1.0]
LINK_COLOURS = {
    "base_link": DARK, "shoulder_link": LIGHT, "upper_arm_link": LIGHT, "elbow_link": DARK, "forearm_link": LIGHT,
    "wrist_pitch_link": DARK, "wrist_roll_link": LIGHT, "jaw_a_link": DARK, "jaw_b_link": DARK, "tip_plate": DARK,
}


def dress(spec: mujoco.MjSpec, width: int, height: int, floor_repeat: int = 20) -> None:
    """Dress a scene for video, in place: a gradient sky, a quiet grid on the geom named `floor`, two-tone arm links
    (any body named `<prefix>/<link>`), shadows, and an offscreen buffer of the video's size."""
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    spec.visual.quality.shadowsize = 4096
    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.97, 0.97, 0.98], rgb2=[0.80, 0.83, 0.87], width=512, height=3072,
    )
    spec.add_texture(
        name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.91, 0.91, 0.92], rgb2=[0.88, 0.88, 0.90], width=512, height=512,
    )
    spec.add_material(name="floor", textures=["", "grid"], texrepeat=[floor_repeat, floor_repeat])
    spec.add_material(name="plastic", specular=0.3, shininess=0.4)
    floor = spec.geom("floor")
    floor.material, floor.rgba = "floor", [1, 1, 1, 1]
    for geom in spec.geoms:
        link = geom.parent.name.partition("/")[2]
        if link in LINK_COLOURS:
            geom.material, geom.rgba = "plastic", LINK_COLOURS[link]


def look_scene(variant: str, oriented: bool, width: int, height: int) -> mujoco.MjModel:
    """`scene.world` with a target, dressed for a video (`dress`), with the target's orientation bars if `oriented`."""
    spec = scene.world(variant, target=True)
    dress(spec, width, height)
    if oriented:
        tasks.add_target_axes(spec.body(scene.TARGET))
    return spec.compile()


def camera(lookat=(0.08, 0.0, 0.34), distance=1.05, azimuth=135.0, elevation=-16.0) -> mujoco.MjvCamera:
    """A free camera. The default frames the whole arm, up to the highest reach targets (about 0.7 m)."""
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, distance, azimuth, elevation
    return cam


class _Copier:
    """Copies world 0's joints and target from the env's model into the look scene, by name."""

    def __init__(self, src: mujoco.MjModel, dst: mujoco.MjModel):
        names = [dst.joint(i).name for i in range(dst.njnt)]
        self.dst_qpos = np.array([dst.joint(n).qposadr[0] for n in names])
        self.src_qpos = torch.tensor([int(src.joint(n).qposadr[0]) for n in names])
        self.src_mocap = int(src.body("target").mocapid[0])
        self.dst_mocap = int(dst.body(scene.TARGET).mocapid[0])

    def __call__(self, data, d: mujoco.MjData) -> None:
        d.qpos[self.dst_qpos] = data.qpos[0, self.src_qpos].cpu().numpy()
        d.mocap_pos[self.dst_mocap] = data.mocap_pos[0, self.src_mocap].cpu().numpy()
        d.mocap_quat[self.dst_mocap] = data.mocap_quat[0, self.src_mocap].cpu().numpy()


def film(env_id: str, checkpoint: str | Path, *, seconds: float = 16.0, hold: float = 4.0, seed: int = 0,
         width: int = 1280, height: int = 720, cam: mujoco.MjvCamera | None = None) -> list[np.ndarray]:
    """The policy's frames, one per control step, for `seconds`, each target held `hold` s."""
    from mujoco_playground._src.rl.rsl_rl import checkpoint as checkpoints

    torch.manual_seed(seed)
    policy_env, every = tasks.decide_every(env_id)  # a slower policy's actions, held over the POLICY_DT task's steps
    wrapped, ppo = evaluate.runner(policy_env, 1, "cpu", resample=(hold, hold), episode_seconds=seconds + 1.0)
    ppo.load(checkpoints.read_checkpoint(str(checkpoint)), map_location="cpu")
    policy = ppo.get_inference_policy(device="cpu")
    sim = wrapped.unwrapped.device_layer.sim
    oriented = env_id.startswith("ArmReachPose")
    model = look_scene(tasks.POSE_VARIANT if oriented else C.DEFAULT_VARIANT, oriented, width, height)
    d = mujoco.MjData(model)
    copy = _Copier(sim.mj_model, model)
    cam = cam or camera()
    frames = []
    with mujoco.Renderer(model, height, width) as renderer, torch.inference_mode():
        obs, _ = wrapped.reset()
        for step in range(round(seconds * FPS)):
            if step % every == 0:
                action = policy(obs)
            obs, _, _, _ = wrapped.step(action)
            copy(sim.data, d)
            mujoco.mj_forward(model, d)
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render().copy())
    wrapped.close()
    return frames


def write_mp4(frames: list[np.ndarray], path: Path, fps: int = FPS) -> None:
    """H.264 in yuv420p, which Google Slides, PowerPoint and browsers all play."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ims: list[ArrayLike] = list(frames)   # imageio's stub takes a list of ArrayLike, and a list's type is invariant
    imageio.mimwrite(path, ims, fps=fps, codec="libx264", quality=9, pixelformat="yuv420p", macro_block_size=8)


def write_gif(mp4: Path, path: Path, fps: int = 25, width: int = 800) -> None:
    """A looping GIF from the MP4, with a palette made for these frames (ffmpeg's palettegen)."""
    vf = f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(mp4), "-vf", vf,
                    "-loop", "0", str(path)], check=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Film a trained reach policy to an MP4 (and a GIF).")
    parser.add_argument("checkpoint", type=Path, help="a model_<iteration>.pt from a training run")
    parser.add_argument("--env", required=True, help="the task, e.g. ArmReach3, ArmReachPose")
    parser.add_argument("--out", type=Path, required=True, help="the .mp4 to write")
    parser.add_argument("--gif", action="store_true", help="also write a looping .gif next to it")
    parser.add_argument("--still", type=float, action="append", default=[], metavar="T",
                        help="also save the frame at T s as a PNG (repeatable)")
    parser.add_argument("--seconds", type=float, default=16.0)
    parser.add_argument("--hold", type=float, default=4.0, help="seconds each target stays put")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args(argv)
    frames = film(args.env, args.checkpoint, seconds=args.seconds, hold=args.hold, seed=args.seed,
                  width=args.width, height=args.height)
    write_mp4(frames, args.out)
    print(f"wrote {args.out} ({len(frames)} frames, {len(frames) / FPS:.1f} s)")
    if args.gif:
        write_gif(args.out, args.out.with_suffix(".gif"))
        print(f"wrote {args.out.with_suffix('.gif')}")
    for t in args.still:
        png = args.out.with_name(f"{args.out.stem}_{t:g}s.png")
        imageio.imwrite(png, frames[min(round(t * FPS), len(frames) - 1)])
        print(f"wrote {png}")


if __name__ == "__main__":
    main()
