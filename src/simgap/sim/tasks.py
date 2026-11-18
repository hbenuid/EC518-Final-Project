"""The arm's Playground tasks, nominal and with M1's domain randomization (docs/sim.md "Environments", docs/methods.md).

- `joint_track_env(joint)`, registered as `ArmJointTrack-<joint>`: one joint follows a smooth reference, the others
  hold a fixed pose. This is the single-joint task every method is compared on.
- `reach_env()`, registered as `ArmReach3`: the tip goes to a target that a holdable pose can reach.

Both take `variant` (a `scene.arm` variant) and `dr`. The controlled joints come from the variant's actuators, so a
scene with more driven joints needs no change here. Targets are absolute joint angles, which go through the driver's
ramp (`components.RampCommands`) as on the real arm.
"""

import functools
import math
import re

import mujoco
import numpy as np
import torch
from reaf.simulation import torch as reaf_torch
from reaf.simulation.torch import DomainRandomizationResetter, action_history, model_randomization, noise
from reaf.simulation.torch import flat_scene as config

from simgap.sim import actuator, scene
from simgap.sim import constants as C
from simgap.sim.components import RampCommands, ReachResetter, ReferenceDevice

P = C.ATTACHMENT_PREFIX

# Where the joints not being tracked are held: upright, the elbow bent 46 deg. Holdable on the full arm. [DESIGN]
HOLD_POSE = {"base_yaw": 0.0, "shoulder_pitch": -0.3, "elbow_pitch": 0.8}
BASE_YAW_SPAN = 1.6  # rad either side of straight ahead: the targets and references stay within it. [DESIGN]
JOINT_MARGIN = 0.05  # rad kept clear of every joint limit and holdable edge. [DESIGN]
HORIZON = 10  # reference samples ahead in the observation: 0.2 s at 50 Hz
EPISODE_SECONDS = 10.0

# M1 (docs/methods.md): observation noise on joint angles, sigma 0.05 deg, as a uniform of the same sigma.
ANGLE_NOISE = math.sqrt(3) * math.radians(0.05)
ACTION_DELAY = (0.0, 0.04)  # s: 0-2 policy steps
DEADBAND = (0.0, math.radians(0.5))  # backlash play, rad


# ---- shared pieces ----------------------------------------------------------------------------------------------


@functools.cache
def controlled_joints(variant: str = C.DEFAULT_VARIANT) -> tuple[str, ...]:
    """The joints the variant's actuators drive, in actuator order (actuators are named after their joints)."""
    m = scene.arm(variant).compile()
    return tuple(m.joint(int(m.actuator_trnid[i, 0])).name for i in range(m.nu))


def _sim() -> config.Sim:
    return config.Sim(
        control_timestep=C.POLICY_DT,
        simulation_timestep=C.TIMESTEP,
        integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    )


def _base_scene(target: bool = False, ghost: bool = False) -> mujoco.MjSpec:
    """The floor the arm is bolted to (z = 0 is the table top), lights, and if asked the reach target or the tracking
    ghost: mocap bodies that touch nothing."""
    spec = mujoco.MjSpec()
    spec.compiler.degree = False  # the URDF's angles are radians
    spec.option.timestep = C.TIMESTEP  # as the arm's own spec, so attaching it raises no option conflict
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.copy_during_attach = True
    spec.stat.center, spec.stat.extent = [0.1, 0.0, 0.3], 0.8
    spec.worldbody.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.0, 1.0, 0.05], rgba=[0.32, 0.34, 0.33, 1.0],
        contype=0, conaffinity=0,
    )
    spec.worldbody.add_light(
        name="key", pos=[0.8, -0.8, 1.6], dir=[-0.45, 0.45, -0.77], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.6, 0.6, 0.6],
    )
    if target:
        body = spec.worldbody.add_body(name="target", mocap=True, pos=[0.2, 0.0, 0.3])
        body.add_geom(
            name="target", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.015, 0.0, 0.0], rgba=[0.95, 0.45, 0.1, 0.5],
            contype=0, conaffinity=0,
        )
    if ghost:
        body = spec.worldbody.add_body(name="ghost", mocap=True)
        body.add_geom(
            name="ghost", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.012, 0.0, 0.0], rgba=[0.2, 0.85, 0.4, 0.45],
            contype=0, conaffinity=0,
        )
    return spec


def _arm_state(variant: str, joints) -> config.Component:
    """Joint angles and velocities; it also carries the arm's spec into the scene."""
    return config.Component(
        reaf_torch.ArticulatedDevice, joint_names=[P + j for j in joints], measurements=["joint_pos", "joint_vel"],
    ).attach(functools.partial(scene.arm, variant), prefix=P)


def _device_processors(joints, dr: bool) -> dict[str, config.Component]:
    """Substep processing of the joint targets, in order: (DR) command delay, then the driver's ramp."""
    caps = actuator.session_caps()
    ramp = config.Component(
        RampCommands, key="arm/ctrl", joints=[P + j for j in joints], kp=[C.KP[j] for j in joints],
        kd=[C.KD[j] for j in joints], speed=caps.speed, accel=caps.accel, deadband=DEADBAND if dr else None,
    )
    if not dr:
        return {"ramp": ramp}
    delay = config.Component(reaf_torch.StochasticSubstepCommands, keys="arm/ctrl", delay=ACTION_DELAY)
    return {"delay": delay, "ramp": ramp}


def _randomization() -> dict[str, config.Component]:
    """M1's model randomization, redrawn every episode (docs/methods.md)."""
    arm = rf"{re.escape(P)}.*"

    def field(name, dist):
        return config.Term(model_randomization.randomize_field, field=name, pattern=arm, noise=dist, trigger="reset")

    terms = {
        "body_mass": field("body_mass", noise.uniform(0.8, 1.2, op="scale")),
        "body_ipos": field("body_ipos", noise.uniform(-0.005, 0.005)),
        "dof_armature": field("dof_armature", noise.uniform(0.5, 2.0, op="scale")),
        "dof_damping": field("dof_damping", noise.uniform(0.0, 0.5, op="replace")),
        "dof_frictionloss": field("dof_frictionloss", noise.uniform(0.0, 0.3, op="replace")),
        "actuator_gains": config.Term(
            model_randomization.randomize_actuator_gains, pattern=arm, kp_noise=noise.uniform(0.7, 1.3, op="scale"),
            kd_noise=noise.uniform(0.7, 1.3, op="scale"), trigger="reset",
        ),
    }
    return {"domain_randomization": config.Component(DomainRandomizationResetter, terms=terms)}


def _absolute_actions(low, high) -> dict[str, config.Component]:
    """Policy action in [-1, 1] -> joint target in [low, high], per joint."""
    low, high = np.asarray(low, np.float32), np.asarray(high, np.float32)
    return {
        "targets": config.Component(
            reaf_torch.TransformActions, output_key="arm/ctrl", scale=((high - low) / 2).tolist(),
            offset=((high + low) / 2).tolist(), clip=(low.tolist(), high.tolist()),
        )
    }


def _action_history(n: int) -> dict[str, config.Component]:
    return {"action_history": config.Component(action_history.ActionHistory, key="actions", feature_shape=(n,))}


def _angle(obs: config.Obs, dr: bool) -> config.Obs:
    return obs.configure(noise=noise.uniform(-ANGLE_NOISE, ANGLE_NOISE)) if dr else obs


# ---- observation, reward and metric terms (functions of the features) --------------------------------------------


def _get(features, key: str) -> torch.Tensor:
    """A feature as (nworld, k): a device bound to one joint returns (nworld,)."""
    x = features[key]
    return x[:, None] if x.ndim == 1 else x


def _value(features, *, key: str) -> torch.Tensor:
    return _get(features, key)


def _difference(features, *, a: str, b: str) -> torch.Tensor:
    return _get(features, a) - _get(features, b)


def _closeness(features, *, a: str, b: str, sigma: float) -> torch.Tensor:
    """exp(-|a - b|^2 / sigma^2), summed over the last axis's squared differences."""
    d2 = (_difference(features, a=a, b=b) ** 2).sum(-1)
    return torch.exp(-d2 / sigma**2)


def _action_rate(features) -> torch.Tensor:
    """|action - previous action|^2. ActionHistory's history holds the step before."""
    return ((_get(features, "actions") - features["actions_history"][:, 0]) ** 2).sum(-1)


def _abs_error_deg(features, *, a: str, b: str) -> torch.Tensor:
    return torch.rad2deg(_difference(features, a=a, b=b).abs()).mean(-1)


def _distance(features, *, a: str, b: str) -> torch.Tensor:
    return torch.linalg.norm(_difference(features, a=a, b=b), dim=-1)


def _gravity_load(model, data, *, dofs: list[int]) -> torch.Tensor:
    """The bias force on each controlled joint: gravity, plus small Coriolis terms while moving."""
    return data.qfrc_bias[:, dofs]


def _over_hold_margin(features, *, caps: list[float]) -> torch.Tensor:
    """How far each joint's gravity load is past HOLD_MARGIN of its cap, as a share of the cap, summed."""
    cap = torch.as_tensor(caps, device=features["load/gravity"].device)
    return torch.relu(features["load/gravity"].abs() / cap - C.HOLD_MARGIN).sum(-1)


def _below_table(features) -> torch.Tensor:
    return torch.relu(C.TABLE_CLEARANCE - features["tip/xpos"][:, 2])


# ---- ArmJointTrack ----------------------------------------------------------------------------------------------


@functools.cache
def track_range(variant: str, joint: str) -> tuple[float, float]:
    """The interval the tracked joint's reference stays in: around HOLD_POSE, holdable with the other joints held,
    JOINT_MARGIN inside every edge, and within BASE_YAW_SPAN for base_yaw."""
    joints = controlled_joints(variant)
    m = scene.arm(variant).compile()
    d = mujoco.MjData(m)
    i = joints.index(joint)
    lo, hi = m.joint(joint).range
    angles = np.arange(lo + JOINT_MARGIN, hi - JOINT_MARGIN, 0.01)
    q = np.array([HOLD_POSE.get(j, 0.0) for j in joints])
    ok = []
    for a in angles:
        q[i] = a
        ok.append(actuator.holdable(m, q, data=d))
    ok = np.array(ok)
    start = int(np.argmin(np.abs(angles - HOLD_POSE.get(joint, 0.0))))
    if not ok[start]:
        raise ValueError(f"{joint}: HOLD_POSE is not holdable on the {variant} arm")
    a, b = start, start
    while a > 0 and ok[a - 1]:
        a -= 1
    while b < len(ok) - 1 and ok[b + 1]:
        b += 1
    low, high = angles[a] + JOINT_MARGIN, angles[b] - JOINT_MARGIN
    if joint == "base_yaw":
        low, high = max(low, -BASE_YAW_SPAN), min(high, BASE_YAW_SPAN)
    return float(low), float(high)


def joint_track_env(joint: str = "base_yaw", variant: str = C.DEFAULT_VARIANT, dr: bool = False) -> config.Environment:
    """One joint follows a reference window; every other controlled joint holds HOLD_POSE.

    Observation: the reference ahead minus the joint angle (0.2 s), the error now, the angle, its velocity, and the last
    action. Action: the joint's target, absolute, mapped onto its range. Reward: tracking (a 2 deg and a 0.5 deg
    kernel) minus the action rate.
    """
    joints = controlled_joints(variant)
    if joint not in joints:
        raise ValueError(f"{joint} is not a controlled joint of the {variant} arm: {joints}")
    low, high = track_range(variant, joint)
    lo_limit, hi_limit = scene.arm(variant).compile().joint(joint).range
    act_low, act_high = max(low - 0.1, lo_limit + 0.02), min(high + 0.1, hi_limit - 0.02)
    caps = actuator.session_caps()
    others = {P + j: (P + j, HOLD_POSE.get(j, 0.0)) for j in joints if j != joint}

    devices = {
        "arm_state": _arm_state(variant, [joint]),
        "arm": config.Component(reaf_torch.ActuatorDevice, targets=[P + joint]),
        "reference": config.Component(
            ReferenceDevice, joint=P + joint, hold=others, low=low, high=high, speed=caps.speed, accel=caps.accel,
            horizon=HORIZON, control_dt=C.POLICY_DT, amplitude=(math.radians(3.0), math.radians(30.0)),
            period=(1.5, 8.0), ghost="ghost", tip=P + scene.TIP_SITE,
        ),
    }
    q, qd = "arm_state/joint_pos", "arm_state/joint_vel"
    observations = {
        "error_ahead": _angle(config.Obs(_difference, a="reference/ahead", b=q), dr).configure(output_shape=(HORIZON,)),
        "error_now": _angle(config.Obs(_difference, a="reference/now", b=q), dr).configure(output_shape=(1,)),
        "joint_pos": _angle(config.Obs(_value, key=q), dr).configure(output_shape=(1,)),
        "joint_vel": config.Obs(_value, key=qd).configure(output_shape=(1,)),
        "last_action": config.Obs(_value, key="actions").configure(output_shape=(1,)),
    }
    rewards = {
        "track": config.Reward(_closeness, a="reference/now", b=q, sigma=math.radians(2.0), weight=1.0),
        "track_fine": config.Reward(_closeness, a="reference/now", b=q, sigma=math.radians(0.5), weight=1.0),
        "action_rate": config.Reward(_action_rate, weight=-0.05),
    }
    metrics = {"abs_error_deg": config.Metric(_abs_error_deg, a="reference/now", b=q, reduce="mean")}
    return config.Environment(
        base_scene=_base_scene(ghost=True),
        device_layer=config.DeviceLayer(devices=devices, command_processors=_device_processors([joint], dr)),
        task_layer=config.TaskLayer(
            rewards=rewards, metrics=metrics, command_feature_producers=_action_history(1),
            command_processors=_absolute_actions([act_low], [act_high]),
        ),
        observation_adapter={"policy": config.ObsGroup(terms=observations, enable_noise=dr)},
        resetters=_randomization() if dr else {},
        sim=_sim(),
        episode_length_secs=EPISODE_SECONDS,
    )


# ---- ArmReach3 --------------------------------------------------------------------------------------------------


def _joint_bounds(variant: str, joints) -> tuple[np.ndarray, np.ndarray]:
    """Where reach targets and actions may put each joint: inside its limits, base_yaw within BASE_YAW_SPAN."""
    m = scene.arm(variant).compile()
    low = np.array([m.joint(j).range[0] + JOINT_MARGIN for j in joints])
    high = np.array([m.joint(j).range[1] - JOINT_MARGIN for j in joints])
    if "base_yaw" in joints:
        i = list(joints).index("base_yaw")
        low[i], high[i] = max(low[i], -BASE_YAW_SPAN), min(high[i], BASE_YAW_SPAN)
    return low, high


@functools.cache
def reach_bank(variant: str = C.DEFAULT_VARIANT, size: int = 4096, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """`size` random holdable poses of the controlled joints, and the tip position of each."""
    joints = controlled_joints(variant)
    m = scene.arm(variant).compile()
    d = mujoco.MjData(m)
    low, high = _joint_bounds(variant, joints)
    rng = np.random.default_rng(seed)
    poses, tips = [], []
    for _ in range(50 * size):
        q = rng.uniform(low, high)
        if actuator.holdable(m, q, data=d):  # leaves d at q, forward-computed
            poses.append(q)
            tips.append(d.site(scene.TIP_SITE).xpos.copy())
            if len(poses) == size:
                return np.array(poses), np.array(tips)
    raise RuntimeError(f"only {len(poses)} holdable poses in {50 * size} draws")


def _dofs_in_scene(variant: str, joints) -> list[int]:
    spec = _base_scene(target=True)
    spec.attach(scene.arm(variant), prefix=P, frame=spec.worldbody.add_frame())
    m = spec.compile()
    return [int(m.joint(P + j).dofadr[0]) for j in joints]


def reach_env(variant: str = C.DEFAULT_VARIANT, dr: bool = False) -> config.Environment:
    """The tip goes to a target; the target moves every 2-4 s. Every target is the tip of a holdable pose.

    Observation: joint angles and velocities, the tip-to-target vector, the target, the last action. Action: absolute
    joint targets within `_joint_bounds`. Reward: closeness (10 cm and 2 cm kernels), minus penalties for gravity loads
    past HOLD_MARGIN of a cap, for the tip below TABLE_CLEARANCE, and for the action rate.
    """
    joints = controlled_joints(variant)
    n = len(joints)
    poses, tips = reach_bank(variant)
    low, high = _joint_bounds(variant, joints)
    devices = {
        "arm_state": _arm_state(variant, joints),
        "arm": config.Component(reaf_torch.ActuatorDevice, targets=[P + j for j in joints]),
        "tip": config.Component(reaf_torch.SiteDevice, site_name=P + scene.TIP_SITE),
        "target": config.Component(reaf_torch.MocapDevice, body_name="target"),
        "load": config.Component(
            reaf_torch.MeasurementDevice,
            measurements={"gravity": config.Term(_gravity_load, output_shape=(n,), dofs=_dofs_in_scene(variant, joints))},
        ),
    }
    q, qd = "arm_state/joint_pos", "arm_state/joint_vel"
    observations = {
        "joint_pos": _angle(config.Obs(q), dr).configure(output_shape=(n,)),
        "joint_vel": config.Obs(qd).configure(output_shape=(n,)),
        "tip_to_target": config.Obs(_difference, a="target/mocap_pos", b="tip/xpos").configure(output_shape=(3,)),
        "target": config.Obs("target/mocap_pos").configure(output_shape=(3,)),
        "last_action": config.Obs("actions").configure(output_shape=(n,)),
    }
    rewards = {
        "reach": config.Reward(_closeness, a="target/mocap_pos", b="tip/xpos", sigma=0.10, weight=1.0),
        "reach_fine": config.Reward(_closeness, a="target/mocap_pos", b="tip/xpos", sigma=0.02, weight=1.0),
        "hold_margin": config.Reward(_over_hold_margin, caps=[C.TORQUE_CAP[j] for j in joints], weight=-5.0),
        "below_table": config.Reward(_below_table, weight=-50.0),
        "action_rate": config.Reward(_action_rate, weight=-0.01),
    }
    metrics = {
        "distance": config.Metric(_distance, a="target/mocap_pos", b="tip/xpos", reduce="last"),
        "hold_margin": config.Metric(_over_hold_margin, caps=[C.TORQUE_CAP[j] for j in joints], reduce="mean"),
    }
    resetters = {
        "reach": config.Component(
            ReachResetter, joints=[P + j for j in joints], actuators=[P + j for j in joints], poses=poses.tolist(),
            tips=tips.tolist(),
        ),
        **(_randomization() if dr else {}),
    }
    return config.Environment(
        base_scene=_base_scene(target=True),
        device_layer=config.DeviceLayer(devices=devices, command_processors=_device_processors(joints, dr)),
        task_layer=config.TaskLayer(
            rewards=rewards, metrics=metrics, command_feature_producers=_action_history(n),
            command_processors=_absolute_actions(low, high),
        ),
        observation_adapter={"policy": config.ObsGroup(terms=observations, enable_noise=dr)},
        resetters=resetters,
        sim=_sim(),
        episode_length_secs=EPISODE_SECONDS,
    )
