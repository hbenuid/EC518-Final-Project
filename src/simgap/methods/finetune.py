"""The pose reach with a frozen delta model in the loop, for fine-tuning the DR policy (P7, M3 in docs/methods.md).

    uv run python -m simgap.sim.train --env=ArmReachPoseDash10-DR-Delta --device=cuda --logdir=runs/m3_s0 \\
        --env_overrides='{"delta_policy": "runs/delta_v1_s0/model_999.pt"}' \\
        --resume_path=runs/posedash_v4b_dr_s0/model_799.pt

ArmReachPoseDash10-DR (`tasks.pose_dash_env`) with two changes, both in the arm's device (`DeltaArm`):
- The servo's target is the ramp's plus Δ = DELTA_SCALE * clip(π_Δ(s, a), -1, 1), the delta model's mean action, worked
  out every POLICY_DT from what it saw in the DeltaAction env (`delta.ClipArm`): the corrected joints' angles, speeds
  and servo targets, and its own last action. wrist_roll gets none.
- The policy observes what the arm's encoders would read (the user's call, Dec 8): each joint's angle minus its Δ, and
  the tip-to-target vector and rotation from those angles, as the live loop works them out on the arm from the
  encoders (`simgap.record.policy`). On the arm, the policy sees only the encoders, and OptiTrack puts the shoulder and
  elbow about 5.5 degrees from them, a gap the encoders cannot see. A policy that observed the sim's own angles would
  stop where its encoders say the target is, and keep that gap; one that observes angle minus Δ learns to aim past
  it. This is ours, not [2]'s: there the joint encoders are the real state.

The rewards are the task's, on the sim's true tip. Each episode starts with Δ = 0 and the ramp on the joints' angles,
so the first fraction of a second moves the joints by Δ. The policy is deployed without Δ, as in [2].
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import mujoco
import numpy as np
import torch
from dm_env import specs
from reaf.simulation import torch as reaf_torch
from reaf.simulation.torch import flat_scene as config

from simgap.methods import delta
from simgap.sim import constants as C
from simgap.sim import scene, tasks

P = C.ATTACHMENT_PREFIX
NORMALIZER_EPS = 1e-2   # RSL-RL's EmpiricalNormalization: (x - mean) / (std + eps)


class FrozenDelta(torch.nn.Module):
    """A trained delta model's mean action, from its RSL-RL checkpoint: the actor's observation normaliser, then its
    MLP (ELU between layers, as `train.DeltaRunnerCfg` trains it)."""

    def __init__(self, checkpoint: str | Path, device: str | torch.device = "cpu"):
        super().__init__()
        sd = torch.load(checkpoint, map_location=device, weights_only=False)["actor_state_dict"]
        self.mean: torch.Tensor
        self.std: torch.Tensor
        self.register_buffer("mean", sd["obs_normalizer._mean"].float())
        self.register_buffer("std", sd["obs_normalizer._std"].float())
        idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.")})
        layers: list[torch.nn.Module] = []
        for n, i in enumerate(idx):
            w, b = sd[f"mlp.{i}.weight"].float(), sd[f"mlp.{i}.bias"].float()
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w)
            lin.bias.data.copy_(b)
            layers.append(lin)
            if n < len(idx) - 1:
                layers.append(torch.nn.ELU())
        self.mlp = torch.nn.Sequential(*layers).to(device)
        self.requires_grad_(False)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp((obs - self.mean) / (self.std + NORMALIZER_EPS))


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


class TipFK:
    """A site's pose for given joint angles, batched in torch: MuJoCo's kinematics (mj_kinematics) along the bodies from
    the world to the site, read off the compiled model. Every joint on the way must be a hinge in `joints`."""

    def __init__(self, model: mujoco.MjModel, site: str, joints: Sequence[str], device: str | torch.device):
        s = model.site(site)
        chain, b = [], int(s.bodyid[0])
        while b:
            chain.append(b)
            b = int(model.body_parentid[b])
        names = list(joints)

        def t(x) -> torch.Tensor:
            return torch.as_tensor(np.asarray(x, np.float64), dtype=torch.float32, device=device)

        def rot(quat) -> np.ndarray:
            mat = np.zeros(9)
            mujoco.mju_quat2Mat(mat, np.asarray(quat, np.float64))
            return mat.reshape(3, 3)

        self._steps = []
        for b in reversed(chain):
            on = [i for i in range(model.njnt) if model.jnt_bodyid[i] == b]
            if len(on) > 1 or (on and model.jnt_type[on[0]] != mujoco.mjtJoint.mjJNT_HINGE):
                raise ValueError(f"body {model.body(b).name}: TipFK takes one hinge per body at most")
            hinge = None
            if on:
                j = on[0]
                col = names.index(model.joint(j).name)   # raises if the chain has a joint not in `joints`
                k = _skew(model.jnt_axis[j])
                hinge = (col, t(model.jnt_pos[j]), t(k), t(k @ k), float(model.qpos0[model.jnt_qposadr[j]]))
            self._steps.append((t(rot(model.body_quat[b])), t(model.body_pos[b]), hinge))
        self._site = (t(model.site_pos[s.id]), t(rot(model.site_quat[s.id])))

    def __call__(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Joint angles (nworld, len(joints)) -> the site's position (nworld, 3) and row-major xmat (nworld, 9)."""
        n = q.shape[0]
        R = torch.eye(3, device=q.device).expand(n, 3, 3)
        p = torch.zeros(n, 3, device=q.device)
        for R_body, p_body, hinge in self._steps:
            p = p + R @ p_body
            R = R @ R_body
            if hinge is not None:
                col, anchor, k, k2, q0 = hinge
                at = p + R @ anchor
                a = (q[:, col] - q0)[:, None, None]
                R = R @ (torch.eye(3, device=q.device) + torch.sin(a) * k + (1 - torch.cos(a)) * k2)
                p = at - R @ anchor
        site_p, site_R = self._site
        return p + R @ site_p, (R @ site_R).reshape(n, 9)


class DeltaArm(reaf_torch.Device):
    """The arm's motors with the frozen delta model between the driver's ramp and the servo, and what the encoders
    would read.

    Commands: `<name>/ctrl`, the ramp's servo targets (`components.RampCommands`). Every `every_s` (the DeltaAction
    env's control step) Δ is worked out anew and held; every physics step the servo gets the ramp's target plus Δ.

    Measurements: `delta` (rad, every joint, 0 where not corrected); `joint_pos`, each joint's angle minus its Δ, the
    encoders' reading; `tip_pos` and `tip_mat`, the tip at those angles (row-major xmat).
    """

    def __init__(
        self,
        name: str = "arm",
        *,
        targets: Sequence[str],
        corrected: Sequence[str],
        policy: str,
        tip_site: str,
        scale: float = delta.DELTA_SCALE,
        every_s: float = C.POLICY_DT,
        nworld: int = 1,
        xpu_device: str = "cuda:0",
    ):
        """targets: the motors, named after their joints, in the order of the ramp's command."""
        self._name, self._targets, self._tip_site = name, list(targets), tip_site
        self._dev = torch.device(xpu_device)
        self._corr = torch.tensor([self._targets.index(j) for j in corrected], device=self._dev)
        self._actor = FrozenDelta(policy, self._dev)
        self._scale, self._every_s = float(scale), float(every_s)
        self._delta = torch.zeros(nworld, len(self._targets), device=self._dev)
        self._last = torch.zeros(nworld, len(corrected), device=self._dev)

    @property
    def name(self) -> str:
        return self._name

    def initialize(self, simulator) -> None:
        m = simulator.mj_model
        self._qpos = torch.tensor([int(m.joint(j).qposadr[0]) for j in self._targets], device=self._dev)
        self._dof = torch.tensor([int(m.joint(j).dofadr[0]) for j in self._targets], device=self._dev)
        self._ctrl_ids = torch.tensor([m.actuator(j).id for j in self._targets], device=self._dev)
        self._dt = float(m.opt.timestep)
        self._every = round(self._every_s / self._dt)
        self._fk = TipFK(m, self._tip_site, self._targets, self._dev)

    def reset(self, simulator, env_mask: torch.Tensor | None = None) -> None:
        del simulator
        mask = torch.ones(self._delta.shape[0], dtype=torch.bool, device=self._dev) if env_mask is None else env_mask
        self._delta = torch.where(mask[:, None], 0.0, self._delta)
        self._last = torch.where(mask[:, None], 0.0, self._last)

    def substep_commands_spec(self) -> Mapping[str, specs.Array]:
        return {f"{self._name}/ctrl": specs.Array(shape=(len(self._targets),), dtype=np.float32)}

    def set_substep_commands(self, simulator, consumed_substep_commands: Mapping[str, torch.Tensor]) -> None:
        data = simulator.data
        ctrl = consumed_substep_commands[f"{self._name}/ctrl"].to(torch.float32)
        k = torch.round(data.time.to(torch.float64) / self._dt).long()
        new = (k % self._every) == 0
        if bool(new.any()):
            c = self._corr
            obs = torch.cat([data.qpos[:, self._qpos[c]].float(), data.qvel[:, self._dof[c]].float(), ctrl[:, c],
                             self._last], dim=-1)
            raw = self._actor(obs)
            self._last = torch.where(new[:, None], raw, self._last)
            fresh = self._delta.clone()
            fresh[:, c] = self._scale * raw.clamp(-1.0, 1.0)
            self._delta = torch.where(new[:, None], fresh, self._delta)
        data.ctrl[:, self._ctrl_ids] = (ctrl + self._delta).to(data.ctrl.dtype)

    def substep_measurements_spec(self) -> Mapping[str, specs.Array]:
        n = len(self._targets)
        return {
            f"{self._name}/delta": specs.Array(shape=(n,), dtype=np.float32),
            f"{self._name}/joint_pos": specs.Array(shape=(n,), dtype=np.float32),
            f"{self._name}/tip_pos": specs.Array(shape=(3,), dtype=np.float32),
            f"{self._name}/tip_mat": specs.Array(shape=(9,), dtype=np.float32),
        }

    def get_measurements(self, simulator) -> Mapping[str, torch.Tensor]:
        q = simulator.data.qpos[:, self._qpos].float() - self._delta
        pos, mat = self._fk(q)
        return {f"{self._name}/delta": self._delta, f"{self._name}/joint_pos": q, f"{self._name}/tip_pos": pos,
                f"{self._name}/tip_mat": mat}


def pose_delta_env(delta_policy: str | None = None, dr: bool = True, policy_dt: float = tasks.DASH_SLOW_DT,
                   **task_args) -> config.Environment:
    """`tasks.pose_dash_env` with the frozen delta model `delta_policy` (an ArmDeltaAction checkpoint) in the loop, and
    the policy observing the encoders' reading (the module's notes). task_args go to `pose_dash_env`."""
    if delta_policy is None:
        raise ValueError("name the delta model: --env_overrides='{\"delta_policy\": \"runs/<run>/model_<n>.pt\"}'")
    cfg = tasks.pose_dash_env(dr=dr, policy_dt=policy_dt, **task_args)
    joints = tasks.POSE_JOINTS
    cfg.device_layer.devices["arm"] = config.Component(
        DeltaArm, targets=[P + j for j in joints], corrected=[P + j for j in delta.DELTA_JOINTS],
        policy=str(delta_policy), tip_site=P + scene.TIP_SITE,
    )
    terms = cfg.observation_adapter["policy"].terms   # same keys, same order: the observation's layout is kept
    terms["joint_pos"] = tasks._angle(config.Obs("arm/joint_pos"), dr).configure(output_shape=(len(joints),))
    terms["tip_to_target"] = config.Obs(tasks._difference, a="target/mocap_pos", b="arm/tip_pos").configure(
        output_shape=(3,))
    terms["rot_to_target"] = config.Obs(tasks._rot_error6d, a="target/mocap_quat", b="arm/tip_mat").configure(
        output_shape=(6,))
    return cfg
