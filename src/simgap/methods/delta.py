"""ASAP's delta action model on the arm (M3, docs/methods.md): the DeltaAction env, in which PPO learns the Δ that makes
the sim follow the real arm as OptiTrack saw it.

    uv run python -m simgap.sim.train --env=ArmDeltaAction --device=cuda --logdir=runs/delta_s0    # on SCC

Each episode starts at a random moment of a recorded clip (`simgap.methods.delta_data`): the sim's joints are put where
OptiTrack saw them, moving as it saw them. For DELTA_HORIZON_S the sim then replays what the arm's driver was told,
the servo's target every physics step (a_real), plus the policy's Δ, held over each control step. The reward is the
sim staying on OptiTrack's angles and speeds, less a penalty on Δ's size (ASAP's code, not its paper: below) and, ours,
on how fast Δ changes.

- Δ is added after the driver's ramp, to the servo's target (the user's call, Dec 8), as ASAP adds it to the PD
  target, and it spans DELTA_SCALE either side.
- Δ corrects DELTA_JOINTS. wrist_roll is left out and held still at the target it had at the episode's start (the
  user's call, Dec 9): its drive slipped in Lab 1, and from train-6 of round 1 on, OptiTrack saw the gripper not roll
  at all while the encoder turned it 30-134 degrees. Δ does not see it either, so it works the same however
  wrist_roll moves where it is used.
- Δ sees the corrected joints' angles, speeds and a_real (the servo's target at the step's start), and its own last
  action: functions of the sim's state and command only, so it runs unchanged in the fine-tuning task.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from dm_env import specs
from reaf.simulation import torch as reaf_torch
from reaf.simulation.torch import flat_scene as config

from simgap.sim import constants as C
from simgap.sim import tasks

REPO = Path(__file__).resolve().parents[3]
P = C.ATTACHMENT_PREFIX
CLIPS = REPO / "runs" / "delta" / "clips_2026-12-08.npz"
JOINTS = tasks.POSE_JOINTS                       # the clips' columns, and the actuated arm joints
STATIC = ("wrist_roll",)
DELTA_JOINTS = tuple(j for j in JOINTS if j not in STATIC)
# Δ's reach per joint, rad: +-11.5 deg. The shoulder and elbow sit 5.4-5.6 deg off their encoders in the clips (Dec 9).
# The same scale is used where Δ is applied in fine-tuning: [2]'s code scales it in one place and not the other.
DELTA_SCALE = 0.2
DELTA_HORIZON_S = 1.0                            # [2]'s ablation: 1 s was best closed-loop
SIGMA_Q = (math.radians(8.0), math.radians(3.0), math.radians(1.0))   # the angle kernels. [DESIGN]
SIGMA_QD = math.radians(10.0)                    # the speed kernel, rad/s. [DESIGN]
QD_WEIGHT = 0.5
# Δ's size: -0.1 * (exp(|a|) - 1), a the policy's action in [-1, 1] per joint. [2]'s code; its paper has
# exp(-|a|) - 1 at -0.2, which as printed would pay for larger actions.
ACTION_NORM = -0.1
ACTION_RATE = -0.1                               # *[ours]*: a jittery Δ would shake the task it is used in


class ClipArm(reaf_torch.Device):
    """The arm driven by a recorded clip plus Δ, and the clip's real state beside the sim's.

    Commands: `<name>/delta`, Δ in rad for each corrected joint, held over the control step. Every physics step, each
    joint's servo gets the recorded target of that step plus its Δ; a static joint gets the target it had when the
    episode started. The resetter puts each world at a clip's row with `start`.

    Measurements (corrected joints, rad): `q` and `qd`, the sim's; `q_real`, `qd_real`, OptiTrack's at the same moment;
    `valid`, 1 where OptiTrack saw the joint then; `a`, the recorded servo target at the step's start; `delta`, the Δ
    last applied.
    """

    def __init__(
        self,
        name: str = "arm",
        *,
        clips: str,
        joints: Sequence[str],
        corrected: Sequence[str],
        static: Sequence[str] = (),
        nworld: int = 1,
        xpu_device: str = "cuda:0",
    ):
        """joints: the actuated joints, in the clips' column order (named as in the scene, with its prefix)."""
        self._name = name
        self._joints = list(joints)
        self._corr = torch.tensor([self._joints.index(j) for j in corrected])
        self._static = torch.tensor([self._joints.index(j) for j in static], dtype=torch.long)
        dev = torch.device(xpu_device)
        with np.load(clips) as f:
            if [P + str(j) for j in f["joints"]] != self._joints:
                raise ValueError(f"{clips} holds {list(f['joints'])}, not {self._joints}")
            q_real, qd_real, q_enc = f["q_real"], f["qd_real"], f["q_enc"]
            self._ctrl = torch.as_tensor(f["ctrl"], dtype=torch.float32, device=dev)   # (rows, sub, joints)
            self._starts = f["starts"].astype(np.int64)
            self._physics_dt, self._control_dt = float(f["physics_dt"]), float(f["control_dt"])
        valid = np.isfinite(q_real) & np.isfinite(qd_real)
        self._valid = torch.as_tensor(valid, device=dev)
        # Where OptiTrack did not see a joint, its row is never scored (valid) and never a start; fill it so no NaN
        # reaches the sim or a reward.
        self._q_real = torch.as_tensor(np.where(valid, q_real, q_enc), dtype=torch.float32, device=dev)
        self._qd_real = torch.as_tensor(np.where(valid, qd_real, 0.0), dtype=torch.float32, device=dev)
        self._sub = self._ctrl.shape[1]
        self._corr, self._static = self._corr.to(dev), self._static.to(dev)
        self._row0 = torch.zeros(nworld, dtype=torch.long, device=dev)
        self._delta = torch.zeros(nworld, len(corrected), device=dev)
        self._hold = torch.zeros(nworld, len(static), device=dev)

    @property
    def name(self) -> str:
        return self._name

    def initialize(self, simulator) -> None:
        m = simulator.mj_model
        if not math.isclose(m.opt.timestep, self._physics_dt):
            raise ValueError(f"the clips were cut for a {self._physics_dt} s physics step, the sim takes {m.opt.timestep}")
        dev = self._row0.device
        self._qpos = torch.tensor([int(m.joint(j).qposadr[0]) for j in self._joints], device=dev)
        self._dof = torch.tensor([int(m.joint(j).dofadr[0]) for j in self._joints], device=dev)
        self._ctrl_ids = torch.tensor([m.actuator(j).id for j in self._joints], device=dev)
        ranges = np.array([m.joint(j).range for j in self._joints], np.float32)
        self._low, self._high = (torch.as_tensor(ranges[:, i], device=dev) for i in (0, 1))

    def start_rows(self, steps: int) -> torch.Tensor:
        """The rows an episode of `steps` control steps may start at: every corrected joint seen there, and the
        episode's last state still inside the same clip."""
        ok = self._valid[:, self._corr].all(1).cpu().numpy()
        rows = [np.flatnonzero(ok[a: b - steps]) + a for a, b in zip(self._starts[:-1], self._starts[1:], strict=True)
                if b - steps > a]
        out = np.concatenate(rows) if rows else np.zeros(0, np.int64)
        if not len(out):
            raise ValueError(f"no clip has {steps} steps to start an episode in")
        return torch.as_tensor(out, device=self._row0.device)

    def start(self, simulator, mask: torch.Tensor, rows: torch.Tensor) -> None:
        """Puts the worlds in `mask` at clip row `rows`: OptiTrack's angles and speeds, a static joint at its target."""
        data, m = simulator.data, mask[:, None]
        self._row0 = torch.where(mask, rows, self._row0)
        q, qd = self._q_real[rows].clone(), self._qd_real[rows].clone()
        target = self._ctrl[rows, 0].clone()
        hold = target[:, self._static]
        q[:, self._static], qd[:, self._static] = hold, 0.0
        q = torch.minimum(torch.maximum(q, self._low), self._high)
        data.qpos[:, self._qpos] = torch.where(m, q.to(data.qpos.dtype), data.qpos[:, self._qpos])
        data.qvel[:, self._dof] = torch.where(m, qd.to(data.qvel.dtype), data.qvel[:, self._dof])
        data.ctrl[:, self._ctrl_ids] = torch.where(m, target.to(data.ctrl.dtype), data.ctrl[:, self._ctrl_ids])
        self._hold = torch.where(m, hold, self._hold)
        self._delta = torch.where(m, 0.0, self._delta)

    def reset(self, simulator, env_mask: torch.Tensor | None = None) -> None:
        del simulator, env_mask   # the resetter calls `start`

    def _row(self, time: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Each world's clip row and physics step within it, from its clock (0 at its reset)."""
        k = torch.round(time.to(torch.float64) / self._physics_dt).long()
        row = (self._row0 + torch.div(k, self._sub, rounding_mode="floor")).clamp(max=len(self._ctrl) - 1)
        return row, k % self._sub

    def substep_commands_spec(self) -> Mapping[str, specs.Array]:
        return {f"{self._name}/delta": specs.Array(shape=(len(self._corr),), dtype=np.float32)}

    def set_substep_commands(self, simulator, consumed_substep_commands: Mapping[str, torch.Tensor]) -> None:
        row, sub = self._row(simulator.data.time)
        target = self._ctrl[row, sub].clone()
        self._delta = consumed_substep_commands[f"{self._name}/delta"].to(target.dtype)
        target[:, self._corr] += self._delta
        target[:, self._static] = self._hold
        simulator.data.ctrl[:, self._ctrl_ids] = target.to(simulator.data.ctrl.dtype)

    def substep_measurements_spec(self) -> Mapping[str, specs.Array]:
        n = len(self._corr)
        return {f"{self._name}/{k}": specs.Array(shape=(n,), dtype=np.float32)
                for k in ("q", "qd", "q_real", "qd_real", "valid", "a", "delta")}

    def get_measurements(self, simulator) -> Mapping[str, torch.Tensor]:
        data, c = simulator.data, self._corr
        row, _ = self._row(data.time)
        return {
            f"{self._name}/q": data.qpos[:, self._qpos[c]].to(torch.float32),
            f"{self._name}/qd": data.qvel[:, self._dof[c]].to(torch.float32),
            f"{self._name}/q_real": self._q_real[row][:, c],
            f"{self._name}/qd_real": self._qd_real[row][:, c],
            f"{self._name}/valid": self._valid[row][:, c].to(torch.float32),
            f"{self._name}/a": self._ctrl[row, 0][:, c],
            f"{self._name}/delta": self._delta,
        }


class ClipResetter(reaf_torch.EnvironmentReset):
    """Starts each episode at a random row of the clips where it has `horizon_s` to run (`ClipArm.start_rows`)."""

    def __init__(self, *, device: str = "arm", horizon_s: float = DELTA_HORIZON_S):
        self._device, self._horizon_s = device, horizon_s

    def on_startup(self) -> None:
        arm = self._env.device_layer.get_device(self._device)
        steps = round(self._horizon_s / self._env.device_layer.control_timestep)
        self._rows = arm.start_rows(steps)

    def on_reset(self, config, env_mask: torch.Tensor) -> None:
        arm = self._env.device_layer.get_device(self._device)
        pick = self._rows[torch.randint(len(self._rows), (self._env.nworld,), device=self._rows.device)]
        arm.start(self._env.device_layer.sim, env_mask, pick)


# ---- reward and metric terms ---------------------------------------------------------------------------------------


def _tracking(features, *, sim: str, real: str, valid: str, sigma: float) -> torch.Tensor:
    """exp(-(sim - real)^2 / sigma^2) per joint, averaged over the joints OptiTrack saw (0 if none)."""
    w = features[valid]
    k = torch.exp(-((features[sim] - features[real]) ** 2) / sigma**2)
    return (k * w).sum(-1) / w.sum(-1).clamp(min=1.0)


def _action_norm(features) -> torch.Tensor:
    return torch.expm1(torch.linalg.norm(features["actions"], dim=-1))


def _error_deg(features, *, joint: int | None = None) -> torch.Tensor:
    """|sim - real| in degrees: one joint's, or the mean over the joints OptiTrack saw."""
    e = torch.rad2deg((features["arm/q"] - features["arm/q_real"]).abs())
    w = features["arm/valid"]
    if joint is not None:
        return e[:, joint] * w[:, joint]
    return (e * w).sum(-1) / w.sum(-1).clamp(min=1.0)


def _delta_deg(features) -> torch.Tensor:
    return torch.rad2deg(features["arm/delta"].abs()).mean(-1)


def delta_env(clips: str = str(CLIPS), horizon_s: float = DELTA_HORIZON_S) -> config.Environment:
    n = len(DELTA_JOINTS)
    devices = {
        "arm_state": tasks._arm_state(tasks.POSE_VARIANT, JOINTS, tasks.dash_ranges()),
        "arm": config.Component(
            ClipArm, clips=clips, joints=[P + j for j in JOINTS], corrected=[P + j for j in DELTA_JOINTS],
            static=[P + j for j in STATIC],
        ),
    }
    observations = {
        "joint_pos": config.Obs("arm/q").configure(output_shape=(n,)),
        "joint_vel": config.Obs("arm/qd").configure(output_shape=(n,)),
        "command": config.Obs("arm/a").configure(output_shape=(n,)),
        "last_action": config.Obs("actions").configure(output_shape=(n,)),
    }
    rewards = {
        **{f"track_{math.degrees(s):.0f}deg": config.Reward(_tracking, sim="arm/q", real="arm/q_real", valid="arm/valid",
                                                             sigma=s) for s in SIGMA_Q},
        "track_speed": config.Reward(_tracking, sim="arm/qd", real="arm/qd_real", valid="arm/valid", sigma=SIGMA_QD,
                                     weight=QD_WEIGHT),
        "action_norm": config.Reward(_action_norm, weight=ACTION_NORM),
        "action_rate": config.Reward(tasks._action_rate, weight=ACTION_RATE),
    }
    metrics = {
        "error_deg": config.Metric(_error_deg, reduce="mean"),
        **{f"error_{j}_deg": config.Metric(_error_deg, joint=i, reduce="mean") for i, j in enumerate(DELTA_JOINTS)},
        "delta_deg": config.Metric(_delta_deg, reduce="mean"),
    }
    return config.Environment(
        base_scene=tasks._base_scene(),
        device_layer=config.DeviceLayer(devices=devices),
        task_layer=config.TaskLayer(
            rewards=rewards, metrics=metrics, command_feature_producers=tasks._action_history(n),
            command_processors={
                "delta": config.Component(
                    reaf_torch.TransformActions, output_key="arm/delta", scale=[DELTA_SCALE] * n,
                    clip=([-DELTA_SCALE] * n, [DELTA_SCALE] * n),
                )
            },
        ),
        observation_adapter={"policy": config.ObsGroup(terms=observations)},
        resetters={"clips": config.Component(ClipResetter, horizon_s=horizon_s)},
        sim=tasks._sim(),
        episode_length_secs=horizon_s,
    )
