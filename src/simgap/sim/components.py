"""reaf components behind the arm's Playground tasks (docs/sim.md, "Environments").

- `RampCommands`: the MKS driver's ramp between the policy's targets and the servo, every physics substep. It is the
  batched torch twin of `actuator.Ramp` plus `actuator.servo_ctrl`, with M1's backlash deadband.
- `ReferenceDevice`: the smooth reference one joint follows in `ArmJointTrack`, read off the sim clock. It also sets
  each episode's start pose.
- `ReachResetter`: start poses and targets for `ArmReach3` and `ArmReachPose`, drawn from a bank of poses the arm can
  hold. For `ArmReachPose` the targets carry an orientation too.

The controlled joints are parameters everywhere, never a fixed three, so the tasks switch to an all-joints scene by
passing its variant.
"""

import math
from collections.abc import Mapping, MutableMapping, Sequence

import numpy as np
import torch
from dm_env import specs
from reaf.simulation import torch as reaf_torch


def ramp_step(pos, vel, goal, speed: float | torch.Tensor, accel: float | torch.Tensor, dt: float):
    """One step of `actuator.Ramp.step`, batched in torch: a trapezoid toward `goal`, capped at speed and accel."""
    err = goal - pos
    brake = torch.sqrt((accel * dt / 2) ** 2 + 2.0 * accel * err.abs()) - accel * dt / 2
    reach = brake.clamp(max=speed)
    vel_new = vel + (torch.sign(err) * reach - vel).clamp(-accel * dt, accel * dt)
    pos_new = pos + vel_new * dt
    crossed = (torch.sign(goal - pos_new) * torch.sign(err) < 0) & (vel_new.abs() <= accel * dt)
    return torch.where(crossed, goal, pos_new), torch.where(crossed, 0.0, vel_new)


class RampCommands(reaf_torch.SubstepCommandsProcessor):
    """Turns the targets under `key` into ramped servo targets, every substep, as the real driver does.

    Each world's ramp starts from its measured joint angles after a reset. With `deadband` = (low, high) in rad, each
    world also gets a backlash play of that width per episode, sampled uniformly (M1, docs/methods.md): the target the
    ramp follows moves only once the command has pushed through the play.
    """

    def __init__(
        self,
        name: str = "ramp",
        *,
        key: str,
        joints: Sequence[str],
        kp: Sequence[float],
        kd: Sequence[float],
        speed: float | Sequence[float],
        accel: float | Sequence[float],
        deadband: tuple[float, float] | None = None,
        nworld: int = 1,
        xpu_device: str = "cuda:0",
        simulation_timestep: float | None = None,
    ):
        """speed and accel: one cap for every joint, or one per joint (`actuator.session_caps(joints=...)`)."""
        if simulation_timestep is None:
            raise ValueError("RampCommands needs the simulation timestep (the builder injects it)")
        self._name = name
        self._key = key
        self._joints = list(joints)
        dev = torch.device(xpu_device)
        n = len(self._joints)

        def per_joint(cap) -> torch.Tensor:
            return torch.as_tensor(np.broadcast_to(np.asarray(cap, np.float32), (n,)).copy(), device=dev)

        self._speed, self._accel, self._dt = per_joint(speed), per_joint(accel), float(simulation_timestep)
        self._deadband_range = deadband
        self._feedforward = torch.tensor([d / p for p, d in zip(kp, kd, strict=True)], device=dev)
        self._pos = torch.zeros(nworld, n, device=dev)
        self._vel = torch.zeros(nworld, n, device=dev)
        self._held = torch.zeros(nworld, n, device=dev)
        self._deadband = torch.zeros(nworld, n, device=dev)
        self._fresh = torch.ones(nworld, dtype=torch.bool, device=dev)
        self._qpos_ids: torch.Tensor | None = None

    @property
    def name(self) -> str:
        return self._name

    def initialize(self, simulator) -> None:
        ids = [int(simulator.mj_model.joint(j).qposadr[0]) for j in self._joints]
        self._qpos_ids = torch.tensor(ids, device=self._pos.device)

    def reset(self, env_mask: torch.Tensor | None = None) -> None:
        mask = torch.ones_like(self._fresh) if env_mask is None else env_mask.to(torch.bool)
        self._fresh |= mask
        if self._deadband_range is not None:
            low, high = self._deadband_range
            sample = low + (high - low) * torch.rand_like(self._deadband)
            self._deadband = torch.where(mask[:, None], sample, self._deadband)

    def produced_substep_commands_keys(self) -> set[str]:
        return {self._key}

    def consumed_substep_commands_spec(self) -> Mapping[str, specs.Array]:
        return {self._key: specs.Array(shape=(), dtype=float)}  # a key-only placeholder, as reaf's own processors use

    def process_substep_commands(self, simulator, substep_commands: MutableMapping[str, torch.Tensor]) -> None:
        goal = substep_commands[self._key].to(self._pos.dtype)
        # Worlds just reset start from where their joints are, at rest, with no play taken up.
        fresh = self._fresh[:, None]
        q = simulator.data.qpos[:, self._qpos_ids].to(self._pos.dtype)
        self._pos = torch.where(fresh, q, self._pos)
        self._vel = torch.where(fresh, 0.0, self._vel)
        self._held = torch.where(fresh, goal, self._held)
        self._fresh[:] = False
        # Backlash play: the followed target stays within the deadband of the command.
        self._held = torch.minimum(torch.maximum(self._held, goal - self._deadband), goal + self._deadband)
        self._pos, self._vel = ramp_step(self._pos, self._vel, self._held, self._speed, self._accel, self._dt)
        substep_commands[self._key] = self._pos + self._feedforward * self._vel


class ReferenceDevice(reaf_torch.Device):
    """A smooth reference for one joint, r(t) = c + sum_i A_i sin(w_i t + phi_i), at the sim's clock.

    Every episode samples two sines (one, a quarter of the time, as in [3]'s test), scaled so the reference stays within
    the session's speed and acceleration caps and inside [low, high]. On reset the tracked joint starts on the
    reference, moving with it, and every other controlled joint is put and held at its `hold` angle.

    Measurements: `<name>/now` = r(t), and `<name>/ahead` = r(t + k * control_dt) for k = 1..horizon.

    With `ghost` (a mocap body) and `tip` (a site) set, the ghost is put every control step where the tip would be if
    the joint were on the reference: the tip turned about the joint's axis by r - q. Tracking well, it sits on the
    tip; lagging, it pulls ahead. It is for looking at, and touches nothing.
    """

    def __init__(
        self,
        name: str = "reference",
        *,
        joint: str,
        hold: Mapping[str, tuple[str, float]],
        low: float,
        high: float,
        speed: float,
        accel: float,
        horizon: int,
        control_dt: float,
        amplitude: tuple[float, float],
        period: tuple[float, float],
        ghost: str | None = None,
        tip: str | None = None,
        nworld: int = 1,
        xpu_device: str = "cuda:0",
    ):
        if (ghost is None) != (tip is None):
            raise ValueError("ghost and tip go together")
        self._name = name
        self._joint = joint
        self._ghost, self._tip = ghost, tip
        self._hold = dict(hold)  # joint name -> (actuator name, angle)
        self._low, self._high = float(low), float(high)
        self._speed, self._accel = float(speed), float(accel)
        self._amplitude, self._period = amplitude, period
        dev = torch.device(xpu_device)
        self._ahead = control_dt * torch.arange(1, horizon + 1, device=dev, dtype=torch.float32)
        self._a = torch.zeros(nworld, 2, device=dev)
        self._w = torch.ones(nworld, 2, device=dev)
        self._phi = torch.zeros(nworld, 2, device=dev)
        self._c = torch.full((nworld,), (self._low + self._high) / 2, device=dev)

    @property
    def name(self) -> str:
        return self._name

    def initialize(self, simulator) -> None:
        model = simulator.mj_model
        dev = self._c.device
        self._qpos = int(model.joint(self._joint).qposadr[0])
        self._dof = int(model.joint(self._joint).dofadr[0])
        self._hold_qpos = torch.tensor([int(model.joint(j).qposadr[0]) for j in self._hold], device=dev, dtype=torch.long)
        self._hold_dof = torch.tensor([int(model.joint(j).dofadr[0]) for j in self._hold], device=dev, dtype=torch.long)
        self._hold_ctrl = torch.tensor([model.actuator(a).id for a, _ in self._hold.values()], device=dev, dtype=torch.long)
        self._hold_angle = torch.tensor([angle for _, angle in self._hold.values()], device=dev)
        if self._ghost is not None:
            self._jnt = int(model.joint(self._joint).id)
            self._mocap = int(model.body(self._ghost).mocapid[0])
            self._site = int(model.site(self._tip).id)

    def _sample(self, mask: torch.Tensor) -> None:
        n, dev = mask.shape[0], mask.device
        u = lambda lo, hi, shape: lo + (hi - lo) * torch.rand(shape, device=dev)  # noqa: E731
        a = u(*self._amplitude, (n, 2))
        a[:, 1] *= (torch.rand(n, device=dev) >= 0.25).float()  # a single sine a quarter of the time
        w = 2 * math.pi / u(*self._period, (n, 2))
        phi = u(0.0, 2 * math.pi, (n, 2))
        # Scale down to 90 % of the caps, and to fit the range.
        peak_speed = (a * w).sum(1)
        peak_accel = (a * w * w).sum(1)
        half_range = (self._high - self._low) / 2
        k = torch.minimum(
            torch.minimum(0.9 * self._speed / peak_speed, 0.9 * self._accel / peak_accel),
            0.999 * half_range / a.sum(1),
        ).clamp(max=1.0)
        a = a * k[:, None]
        span = a.sum(1)
        c = u(0.0, 1.0, (n,)) * (self._high - self._low - 2 * span) + self._low + span
        m = mask[:, None]
        self._a, self._w, self._phi = torch.where(m, a, self._a), torch.where(m, w, self._w), torch.where(m, phi, self._phi)
        self._c = torch.where(mask, c, self._c)

    def value(self, t: torch.Tensor) -> torch.Tensor:
        """r at times t, shape (nworld,) or (nworld, k)."""
        tt = t[..., None]
        extra = (None,) * (t.ndim - 1)
        a, w, phi = (x[(slice(None), *extra, slice(None))] for x in (self._a, self._w, self._phi))
        return self._c[(slice(None), *extra)] + (a * torch.sin(w * tt + phi)).sum(-1)

    def rate(self, t: torch.Tensor) -> torch.Tensor:
        """dr/dt at times t, shape (nworld,)."""
        return (self._a * self._w * torch.cos(self._w * t[:, None] + self._phi)).sum(-1)

    def reset(self, simulator, env_mask: torch.Tensor | None = None) -> None:
        data = simulator.data
        mask = torch.ones_like(self._c, dtype=torch.bool) if env_mask is None else env_mask.to(torch.bool)
        self._sample(mask)
        t = torch.zeros_like(self._c)  # the simulator's reset puts every reset world's clock at 0
        m = mask[:, None]
        data.qpos[:, self._qpos] = torch.where(mask, self.value(t), data.qpos[:, self._qpos])
        data.qvel[:, self._dof] = torch.where(mask, self.rate(t), data.qvel[:, self._dof])
        if len(self._hold):
            hold = self._hold_angle.expand(mask.shape[0], -1)
            data.qpos[:, self._hold_qpos] = torch.where(m, hold, data.qpos[:, self._hold_qpos])
            data.qvel[:, self._hold_dof] = torch.where(m, 0.0, data.qvel[:, self._hold_dof])
            data.ctrl[:, self._hold_ctrl] = torch.where(m, hold, data.ctrl[:, self._hold_ctrl])

    def on_step(self, simulator) -> None:
        if self._ghost is None:
            return
        data = simulator.data
        delta = self.value(data.time.to(self._c.dtype)) - data.qpos[:, self._qpos]
        axis, anchor = data.xaxis[:, self._jnt], data.xanchor[:, self._jnt]
        v = data.site_xpos[:, self._site] - anchor
        # Rodrigues: v turned by delta about the unit axis.
        cos, sin = torch.cos(delta)[:, None], torch.sin(delta)[:, None]
        along = (axis * v).sum(-1, keepdim=True) * axis
        turned = v * cos + torch.linalg.cross(axis, v) * sin + along * (1 - cos)
        data.mocap_pos[:, self._mocap] = (anchor + turned).to(data.mocap_pos.dtype)

    def substep_measurements_spec(self) -> Mapping[str, specs.Array]:
        return {
            f"{self._name}/now": specs.Array(shape=(1,), dtype=np.float32),
            f"{self._name}/ahead": specs.Array(shape=(self._ahead.shape[0],), dtype=np.float32),
        }

    def get_measurements(self, simulator) -> Mapping[str, torch.Tensor]:
        t = simulator.data.time.to(self._c.dtype)
        return {
            f"{self._name}/now": self.value(t)[:, None],
            f"{self._name}/ahead": self.value(t[:, None] + self._ahead),
        }


class ReachResetter(reaf_torch.EnvironmentReset):
    """Starts each episode in a pose drawn from `poses`, and puts the target at a tip position drawn from `tips`.

    Both banks hold only poses the arm can hold (`actuator.holdable`), so every target is reachable without leaving
    that region. The target moves to a new draw every `resample` seconds (uniform in the range) within an episode.
    With `quats` (w, x, y, z), one per tip, the target also takes that tip's orientation, from the same draw.
    """

    def __init__(
        self,
        *,
        joints: Sequence[str],
        actuators: Sequence[str],
        poses: Sequence[Sequence[float]],
        tips: Sequence[Sequence[float]],
        quats: Sequence[Sequence[float]] | None = None,
        target: str = "target",
        resample: Sequence[float] = (2.0, 4.0),
        starts: Sequence[Sequence[float]] | None = None,
        start_share: float = 0.0,
    ):
        """starts, start_share: that share of episodes starts in one of `starts` (e.g. the real arm's preset) instead of
        a bank pose."""
        self._joints, self._actuators = list(joints), list(actuators)
        self._poses_np, self._tips_np = np.asarray(poses, np.float32), np.asarray(tips, np.float32)
        self._starts_np = None if starts is None else np.asarray(starts, np.float32)
        self._start_share = float(start_share)
        self._quats_np = None if quats is None else np.asarray(quats, np.float32)
        if self._quats_np is not None and self._quats_np.shape != (len(self._tips_np), 4):
            raise ValueError(f"quats must be one (w, x, y, z) per tip, not {self._quats_np.shape}")
        self._target, self._resample = target, tuple(resample)

    def on_startup(self) -> None:
        dev = torch.device(self._env.xpu_device)
        model = self._env.device_layer.sim.mj_model
        self._poses = torch.as_tensor(self._poses_np, device=dev)
        self._tips = torch.as_tensor(self._tips_np, device=dev)
        self._quats = None if self._quats_np is None else torch.as_tensor(self._quats_np, device=dev)
        self._starts = None if self._starts_np is None else torch.as_tensor(self._starts_np, device=dev)
        self._qpos = torch.tensor([int(model.joint(j).qposadr[0]) for j in self._joints], device=dev)
        self._dof = torch.tensor([int(model.joint(j).dofadr[0]) for j in self._joints], device=dev)
        self._ctrl = torch.tensor([model.actuator(a).id for a in self._actuators], device=dev)
        n = self._env.nworld
        self._since = torch.zeros(n, device=dev)
        self._next = self._draw_times(n, dev)

    def _draw_times(self, n: int, dev) -> torch.Tensor:
        lo, hi = self._resample
        return lo + (hi - lo) * torch.rand(n, device=dev)

    def _move_target(self, mask: torch.Tensor) -> None:
        """A new draw from the bank for the worlds in `mask`: the tip position, and its orientation if banked."""
        target = self._env.device_layer.get_device(self._target)
        i = torch.randint(len(self._tips), (self._env.nworld,), device=self._tips.device)
        target.set_pos(mask, self._tips[i])
        if self._quats is not None:
            target.set_quat(mask, self._quats[i])

    def on_reset(self, config, env_mask: torch.Tensor) -> None:
        sim = self._env.device_layer.sim
        n = self._env.nworld
        q = self._poses[torch.randint(len(self._poses), (n,), device=self._poses.device)]
        if self._starts is not None and self._start_share > 0.0:
            start = self._starts[torch.randint(len(self._starts), (n,), device=self._starts.device)]
            q = torch.where((torch.rand(n, device=q.device) < self._start_share)[:, None], start, q)
        m = env_mask[:, None]
        sim.data.qpos[:, self._qpos] = torch.where(m, q, sim.data.qpos[:, self._qpos])
        sim.data.qvel[:, self._dof] = torch.where(m, 0.0, sim.data.qvel[:, self._dof])
        sim.data.ctrl[:, self._ctrl] = torch.where(m, q, sim.data.ctrl[:, self._ctrl])
        self._move_target(env_mask)
        self._since = torch.where(env_mask, 0.0, self._since)
        self._next = torch.where(env_mask, self._draw_times(n, self._since.device), self._next)

    def on_step(self) -> None:
        if not hasattr(self, "_since"):
            return
        n = self._env.nworld
        self._since = self._since + self._env.device_layer.control_timestep
        due = self._since >= self._next
        self._move_target(due)
        self._since = torch.where(due, 0.0, self._since)
        self._next = torch.where(due, self._draw_times(n, self._since.device), self._next)



class VelocityTargets(reaf_torch.SubstepCommandsProcessor):
    """The policy's action as joint speeds (docs/project-log.md P2): each joint's target moves at action * speed, clipped to
    [low, high], and the driver's ramp (`RampCommands`, after this) follows it. An action of 0 holds the target still,
    so a policy that wiggles has to keep changing its action, which the task's action-rate penalty prices.

    A world just reset starts its target at its measured joint angles. The action is held over a control step, so
    integrating it every substep moves the target action * speed * dt per step, which is what the real arm's loop
    (P4) does once per step, starting from the encoders' angles.

    deadzone: an action under this, in absolute value, counts as 0, so a policy's small corrections cannot start a
    back-and-forth; a move is at least deadzone * speed (not rescaled). The real arm's loop applies the same rule.
    """

    def __init__(
        self,
        name: str = "velocity",
        *,
        key: str,
        joints: Sequence[str],
        speed: Sequence[float],
        low: Sequence[float],
        high: Sequence[float],
        deadzone: float = 0.0,
        nworld: int = 1,
        xpu_device: str = "cuda:0",
        simulation_timestep: float | None = None,
    ):
        """speed: each joint's cap (`actuator.session_caps`), rad/s. low, high: the target's bounds, rad."""
        if simulation_timestep is None:
            raise ValueError("VelocityTargets needs the simulation timestep (the builder injects it)")
        if not 0.0 <= deadzone < 1.0:
            raise ValueError(f"deadzone must be in [0, 1), not {deadzone}")
        self._deadzone = float(deadzone)
        self._name, self._key, self._joints = name, key, list(joints)
        dev = torch.device(xpu_device)

        def per_joint(x) -> torch.Tensor:
            return torch.as_tensor(np.asarray(x, np.float32), device=dev)

        self._speed, self._low, self._high = per_joint(speed), per_joint(low), per_joint(high)
        self._dt = float(simulation_timestep)
        self._target = torch.zeros(nworld, len(self._joints), device=dev)
        self._fresh = torch.ones(nworld, dtype=torch.bool, device=dev)
        self._qpos_ids: torch.Tensor | None = None

    @property
    def name(self) -> str:
        return self._name

    def initialize(self, simulator) -> None:
        ids = [int(simulator.mj_model.joint(j).qposadr[0]) for j in self._joints]
        self._qpos_ids = torch.tensor(ids, device=self._target.device)

    def reset(self, env_mask: torch.Tensor | None = None) -> None:
        mask = torch.ones_like(self._fresh) if env_mask is None else env_mask.to(torch.bool)
        self._fresh |= mask

    def produced_substep_commands_keys(self) -> set[str]:
        return {self._key}

    def consumed_substep_commands_spec(self) -> Mapping[str, specs.Array]:
        return {self._key: specs.Array(shape=(), dtype=float)}  # a key-only placeholder, as reaf's own processors use

    def process_substep_commands(self, simulator, substep_commands: MutableMapping[str, torch.Tensor]) -> None:
        action = substep_commands[self._key].to(self._target.dtype).clamp(-1.0, 1.0)
        action = torch.where(action.abs() < self._deadzone, torch.zeros_like(action), action)
        q = simulator.data.qpos[:, self._qpos_ids].to(self._target.dtype)
        self._target = torch.where(self._fresh[:, None], q, self._target)
        self._fresh[:] = False
        self._target = torch.minimum(torch.maximum(self._target + action * self._speed * self._dt, self._low),
                                     self._high)
        substep_commands[self._key] = self._target.clone()
