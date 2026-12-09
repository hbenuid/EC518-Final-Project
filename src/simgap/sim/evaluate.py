"""The settled error of a trained reach policy, in sim (docs/sim.md, "Evaluating a reach policy").

    uv run python -m simgap.sim.evaluate --env=ArmReach3 runs/reach3_s0/model_1499.pt
    uv run python -m simgap.sim.evaluate --env=ArmReachPose runs/pose_s0/model_2999.pt runs/pose_dr_s0/model_2999.pt

The trainer's own `Metrics/distance` is read at an episode's last step, often while the tip is still on its way to a
target that has just moved. Here each target is held for `--hold` seconds instead, longer than its moves take at the
session caps: 5 s for ArmReach3, whose slowest moves take 3-4 s, and 10 s (one target per episode) for ArmReachPose,
whose wrist rolls make 19 % of moves take over 4 s. The error is read 3 control steps before each target moves, with
the policy's mean action (no exploration noise). The env is the task's own: `-DR` tasks run in randomized worlds.

Reported over every world and hold: the median, mean and 90th percentile of the tip's distance to its target, for
`ArmReachPose` the angle between the tip's and the target's orientations, and the wiggle: the arm's joints' mean speed
over the WIGGLE_SECONDS before each reading, when a settled arm should be still. ArmReachPoseDash holds each target
14 s, since its moves at the dashboard's speeds take up to 12 s.
"""

import argparse
import dataclasses
from pathlib import Path

import numpy as np
import torch

from simgap.sim import constants as C
from simgap.sim import scene, tasks, train

READ_BEFORE = 3  # control steps before a target moves
WIGGLE_SECONDS = 2.0  # the window before each reading whose joint speeds are the wiggle


@dataclasses.dataclass(frozen=True)
class Settled:
    """Settled errors, one per world and hold."""

    distance: np.ndarray  # m
    angle: np.ndarray | None  # deg, for tasks with an orientation target
    speed: np.ndarray  # deg/s, the arm's joints' mean speed over the WIGGLE_SECONDS before the reading

    def summary(self) -> dict[str, float]:
        out = {}
        for name, x, scale in (("distance_mm", self.distance, 1e3), ("angle_deg", self.angle, 1.0),
                               ("speed_dps", self.speed, 1.0)):
            if x is not None:
                x = x * scale
                out |= {f"{name}_median": float(np.median(x)), f"{name}_mean": float(x.mean()),
                        f"{name}_p90": float(np.percentile(x, 90))}
        return out


def runner(env_id: str, nworld: int, device: str = "cpu", **env_args):
    """The task's env, wrapped for RSL-RL, and an untrained PPO runner on it with the task's own config."""
    from mujoco_playground._src.rl import env_registry  # private API, as in train.py
    from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper
    from rsl_rl.runners import OnPolicyRunner

    train.register()
    entry = env_registry.get(env_id)
    cfg = dataclasses.replace(entry.runner_cfg, nworld=nworld)
    env = entry.env_builder(nworld=nworld, device=device, **env_args)
    wrapped = vecenv_wrapper.RslRlVecEnvWrapper(env, clip_actions=cfg.clip_actions, cfg=cfg.vecenv_wrapper_cfg)
    return wrapped, OnPolicyRunner(wrapped, dataclasses.asdict(cfg), device=device)


def default_hold(env_id: str) -> float:
    if env_id.startswith("ArmReachPoseDash"):
        return 14.0
    return 10.0 if env_id.startswith("ArmReachPose") else 5.0


def default_episode(env_id: str) -> float:
    return tasks.DASH_EPISODE_SECONDS if env_id.startswith("ArmReachPoseDash") else tasks.EPISODE_SECONDS


def evaluate(env_id: str, checkpoint: str | Path, nworld: int = 256, hold: float | None = None, seed: int = 0,
             device: str = "cpu", **env_args) -> Settled:
    """Run one episode in `nworld` worlds with each target held `hold` s (`default_hold`), and read the settled
    errors. env_args go to the task, e.g. `delta_policy` for a -Delta task."""
    hold = default_hold(env_id) if hold is None else hold
    from mujoco_playground._src.rl.rsl_rl import checkpoint as checkpoints

    torch.manual_seed(seed)
    episode = default_episode(env_id)
    policy_env, every = tasks.decide_every(env_id)  # a slower policy's actions, held over the POLICY_DT task's steps
    wrapped, ppo = runner(policy_env, nworld, device, resample=(hold, hold), episode_seconds=episode, **env_args)
    ppo.load(checkpoints.read_checkpoint(str(checkpoint)), map_location=device)
    policy = ppo.get_inference_policy(device=device)

    env = wrapped.unwrapped
    sim = env.device_layer.sim
    model = sim.mj_model
    site = model.site(C.ATTACHMENT_PREFIX + scene.TIP_SITE).id
    mocap = int(model.body("target").mocapid[0])
    oriented = env_id.startswith("ArmReachPose")
    per_hold = round(hold / C.POLICY_DT)
    reads = {k * per_hold - READ_BEFORE for k in range(1, round(episode / C.POLICY_DT) // per_hold + 1)}
    if not reads:
        raise ValueError(f"--hold {hold} s is longer than an episode ({episode} s)")
    # The arm's joints, the jaw's not: it is held still.
    arm = [i for i in range(model.nu) if "jaw" not in model.joint(int(model.actuator_trnid[i, 0])).name]
    dofs = torch.tensor([int(model.jnt_dofadr[int(model.actuator_trnid[i, 0])]) for i in arm])
    window = round(WIGGLE_SECONDS / C.POLICY_DT)

    distance, angle, speed, speeds = [], [], [], []
    obs, _ = wrapped.reset()
    with torch.inference_mode():
        for step in range(1, max(reads) + 1):
            if (step - 1) % every == 0:
                action = policy(obs)
            obs, _, _, _ = wrapped.step(action)
            speeds.append(torch.rad2deg(sim.data.qvel[:, dofs].abs()).mean(-1).cpu().numpy())
            if step in reads:
                speed.append(np.mean(speeds[-window:], axis=0))
                data = sim.data
                tip, target = data.site_xpos[:, site], data.mocap_pos[:, mocap]
                distance.append(torch.linalg.norm(tip - target, dim=-1).cpu().numpy())
                if oriented:
                    f = {"tip": data.site_xmat[:, site].reshape(-1, 9), "target": data.mocap_quat[:, mocap]}
                    angle.append(tasks._angle_deg(f, a="target", b="tip").cpu().numpy())
    wrapped.close()
    return Settled(distance=np.concatenate(distance), angle=np.concatenate(angle) if oriented else None,
                   speed=np.concatenate(speed))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Settled tip error of trained reach policies, in sim.")
    parser.add_argument("checkpoints", nargs="+", type=Path, help="model_<iteration>.pt files from training runs")
    parser.add_argument("--env", required=True, help="the task, e.g. ArmReach3, ArmReachPose-DR")
    parser.add_argument("--nworld", type=int, default=256)
    parser.add_argument("--hold", type=float,
                        help="seconds each target stays put (default: 5, 10 for ArmReachPose, 14 for ArmReachPoseDash)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    for path in args.checkpoints:
        s = evaluate(args.env, path, nworld=args.nworld, hold=args.hold, seed=args.seed, device=args.device).summary()
        line = f"{path}: distance median {s['distance_mm_median']:.1f} mm, mean {s['distance_mm_mean']:.1f}, " \
               f"p90 {s['distance_mm_p90']:.1f}"
        if "angle_deg_median" in s:
            line += f" | angle median {s['angle_deg_median']:.1f} deg, mean {s['angle_deg_mean']:.1f}, " \
                    f"p90 {s['angle_deg_p90']:.1f}"
        line += f" | wiggle median {s['speed_dps_median']:.1f} deg/s, mean {s['speed_dps_mean']:.1f}, " \
                f"p90 {s['speed_dps_p90']:.1f}"
        print(line)


if __name__ == "__main__":
    main()
