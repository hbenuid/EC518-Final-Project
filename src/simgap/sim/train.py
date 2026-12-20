"""Train a policy on one of the arm's tasks, with Playground 1.0.1's RSL-RL trainer (docs/sim.md, "Environments").

    uv run python -m simgap.sim.train --env=ArmJointTrack-base_yaw --device=cpu --logdir=runs/track_base_yaw_s0
    uv run python -m simgap.sim.train --env=ArmReach3-DR --device=cuda --logdir=runs/reach3_dr_s0   # on SCC

All of Playground's trainer flags work unchanged: --seed, --overrides (runner config, e.g. '{"nworld": 64}'),
--env_overrides (task arguments, e.g. '{"variant": "truncated"}'), --resume_path, --wp_kernel_cache_dir.

Registered tasks, for each controlled joint of the default variant:
- ArmJointTrack-<joint>, ArmJointTrack-<joint>-DR
- ArmReach3, ArmReach3-DR
- ArmReachPose, ArmReachPose-DR: position and orientation, on the "all" arm with the wrist driven
- ArmReachPoseDash, ArmReachPoseDash-DR: the pose reach under the real arm's rules (docs/project-log.md P2), the one run on the arm
- ArmReachPoseDash10, ArmReachPoseDash10-DR: the same, the policy deciding 10 times a second instead of 50
- ArmDeltaAction: ASAP's delta action model, fitted to the arm's recorded runs (M3, `simgap.methods.delta`); its clips
  from `--env_overrides='{"clips": "runs/delta/<clips>.npz"}'`, by default `delta.CLIPS`
- ArmReachPoseDash10-DR-Delta, ArmReachPoseDash-DR-Delta, and without DR ArmReachPoseDash10-Delta,
  ArmReachPoseDash-Delta: ArmReachPoseDash(10)(-DR) with a frozen delta model in the loop, for fine-tuning (P7,
  `simgap.methods.finetune`), named with `--env_overrides='{"delta_policy": "..."}'`
"""

import dataclasses
import functools

from absl import app
from mujoco_playground._src.rl import env_registry  # private API: bump Playground only on purpose (docs/sim.md)
from mujoco_playground.rl.rsl_rl import rsl_config

from simgap.methods import delta, finetune
from simgap.sim import tasks


def _ppo(cfg: rsl_config.RslRlOnPolicyRunnerCfg, hidden: tuple[int, ...], init_std: float) -> None:
    for model in (cfg.actor, cfg.critic):
        model.hidden_dims = hidden
        model.activation = "elu"
        model.obs_normalization = True
    cfg.actor.distribution_cfg = rsl_config.RslRlDistributionCfg(init_std=init_std)
    a = cfg.algorithm
    a.num_learning_epochs, a.num_mini_batches, a.learning_rate, a.schedule = 5, 4, 1e-3, "adaptive"
    a.gamma, a.lam, a.desired_kl, a.entropy_coef, a.max_grad_norm = 0.99, 0.95, 0.01, 0.002, 1.0


@dataclasses.dataclass
class JointTrackRunnerCfg(rsl_config.RslRlOnPolicyRunnerCfg):
    """Single-joint tracking: a small MLP, trained on the desktop CPU."""

    nworld: int = 256
    max_iterations: int = 200  # base_yaw converged by ~100 (0.2 deg mean error) and drifted slightly after 160
    num_steps_per_env: int = 24
    save_interval: int = 50
    experiment_name: str = "ArmJointTrack"
    obs_groups: dict[str, list[str]] = dataclasses.field(
        default_factory=lambda: {"actor": ["policy"], "critic": ["policy"]}
    )

    def __post_init__(self):
        _ppo(self, hidden=(128, 128), init_std=0.3)


@dataclasses.dataclass
class ReachRunnerCfg(rsl_config.RslRlOnPolicyRunnerCfg):
    """The reach: thousands of worlds, on an SCC GPU. On the desktop, a smoke run with '{"nworld": 64}'."""

    nworld: int = 4096
    max_iterations: int = 1500
    num_steps_per_env: int = 24
    save_interval: int = 100
    experiment_name: str = "ArmReach3"
    obs_groups: dict[str, list[str]] = dataclasses.field(
        default_factory=lambda: {"actor": ["policy"], "critic": ["policy"]}
    )

    def __post_init__(self):
        _ppo(self, hidden=(256, 256, 128), init_std=0.3)


@dataclasses.dataclass
class PoseRunnerCfg(ReachRunnerCfg):
    """The pose reach: ArmReach3's runner, run twice as long for six joints and an orientation."""

    max_iterations: int = 3000
    save_interval: int = 250
    experiment_name: str = "ArmReachPose"


@dataclasses.dataclass
class DeltaRunnerCfg(rsl_config.RslRlOnPolicyRunnerCfg):
    """The delta action model: [2]'s actor-critic, an MLP of 512, 256 and 128 ELU units, at its 1e-3 learning rate."""

    nworld: int = 4096
    max_iterations: int = 1000
    num_steps_per_env: int = 24
    save_interval: int = 100
    experiment_name: str = "ArmDeltaAction"
    obs_groups: dict[str, list[str]] = dataclasses.field(
        default_factory=lambda: {"actor": ["policy"], "critic": ["policy"]}
    )

    def __post_init__(self):
        _ppo(self, hidden=(512, 256, 128), init_std=0.3)


def task_ids() -> list[str]:
    ids = []
    for joint in tasks.controlled_joints():
        ids += [f"ArmJointTrack-{joint}", f"ArmJointTrack-{joint}-DR"]
    return ids + ["ArmReach3", "ArmReach3-DR", "ArmReachPose", "ArmReachPose-DR", "ArmReachPoseDash",
                  "ArmReachPoseDash-DR", "ArmReachPoseDash10", "ArmReachPoseDash10-DR", "ArmDeltaAction",
                  "ArmReachPoseDash-DR-Delta", "ArmReachPoseDash10-DR-Delta", "ArmReachPoseDash-Delta",
                  "ArmReachPoseDash10-Delta"]


def register() -> None:
    """Add the arm's tasks to Playground's registry. Safe to call twice."""
    for env_id in task_ids():
        if env_id in env_registry._REGISTRY:  # its only lookup, get(), raises for a missing id
            continue
        dr = env_id.endswith("-DR")
        if env_id == "ArmDeltaAction":
            env_registry.register(env_id, DeltaRunnerCfg(), delta.delta_env)
        elif env_id.endswith("-Delta"):
            slow = env_id.startswith("ArmReachPoseDash10")
            env_fn = functools.partial(finetune.pose_delta_env, dr=env_id.endswith("-DR-Delta"),
                                       policy_dt=tasks.DASH_SLOW_DT if slow else tasks.C.POLICY_DT)
            env_registry.register(env_id, PoseRunnerCfg(experiment_name=env_id), env_fn)
        elif env_id.startswith("ArmJointTrack-"):
            joint = env_id.removeprefix("ArmJointTrack-").removesuffix("-DR")
            env_fn = functools.partial(tasks.joint_track_env, joint=joint, dr=dr)
            env_registry.register(env_id, JointTrackRunnerCfg(experiment_name=env_id), env_fn)
        elif env_id.startswith("ArmReachPoseDash"):
            slow = env_id.startswith("ArmReachPoseDash10")
            env_fn = functools.partial(tasks.pose_dash_env, dr=dr,
                                       policy_dt=tasks.DASH_SLOW_DT if slow else tasks.C.POLICY_DT)
            env_registry.register(env_id, PoseRunnerCfg(experiment_name=env_id), env_fn)
        elif env_id.startswith("ArmReachPose"):
            env_registry.register(env_id, PoseRunnerCfg(experiment_name=env_id), functools.partial(tasks.pose_env, dr=dr))
        else:
            env_registry.register(env_id, ReachRunnerCfg(experiment_name=env_id), functools.partial(tasks.reach_env, dr=dr))


def main() -> None:
    register()
    from mujoco_playground.rl.rsl_rl import train as playground_train  # defines the trainer's flags

    app.run(playground_train.main)


if __name__ == "__main__":
    main()
