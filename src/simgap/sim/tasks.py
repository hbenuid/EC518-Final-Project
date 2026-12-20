"""The arm's Playground tasks, nominal and with M1's domain randomization (docs/sim.md "Environments", docs/methods.md).

- `joint_track_env(joint)`, registered as `ArmJointTrack-<joint>`: one joint follows a smooth reference, the others
  hold a fixed pose. This is the single-joint task every method is compared on.
- `reach_env()`, registered as `ArmReach3`: the tip goes to a target that a holdable pose can reach.
- `pose_env()`, registered as `ArmReachPose`: the tip goes to a target position *and* orientation, on the "all" arm
  with the wrist driven and the gripper held.

The first two take `variant` (a `scene.arm` variant) and `dr`. Their controlled joints come from the variant's
actuators. `pose_env` always uses the "all" arm, and drives POSE_JOINTS. Targets are absolute joint angles, which go
through the driver's ramp (`components.RampCommands`) as on the real arm.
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

from simgap.sim import actuator, clearance, scene
from simgap.sim import constants as C
from simgap.sim.components import RampCommands, ReachResetter, ReferenceDevice, VelocityTargets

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


def _sim(control_timestep: float = C.POLICY_DT) -> config.Sim:
    return config.Sim(
        control_timestep=control_timestep,
        simulation_timestep=C.TIMESTEP,
        integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    )


def _base_scene(target: bool = False, ghost: bool = False, target_axes: bool = False) -> mujoco.MjSpec:
    """The floor the arm is bolted to (z = 0 is the table top), lights, and if asked the reach target or the tracking
    ghost: mocap bodies that touch nothing.

    target_axes: the target also shows its orientation, in the tip site's frame. A long bar runs back along -z, where
    the gripper should lie. A short one points along +x, for the roll about the gripper's axis."""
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
        if target_axes:
            add_target_axes(body)
    if ghost:
        body = spec.worldbody.add_body(name="ghost", mocap=True)
        body.add_geom(
            name="ghost", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.012, 0.0, 0.0], rgba=[0.2, 0.85, 0.4, 0.45],
            contype=0, conaffinity=0,
        )
    return spec


def add_target_axes(body: mujoco.MjsBody) -> None:
    """Visual-only bars on a target body, in the tip site's frame: the gripper's line back along -z, and +x for roll.
    They are named after the body (`target_approach`, `target_roll`), so a scene can hold several targets."""
    body.add_geom(
        name=f"{body.name}_approach", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, -0.08, 0, 0, -0.015],
        size=[0.004, 0.0, 0.0], rgba=[0.95, 0.45, 0.1, 0.5], contype=0, conaffinity=0,
    )
    body.add_geom(
        name=f"{body.name}_roll", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.015, 0, 0, 0.04, 0, 0],
        size=[0.003, 0.0, 0.0], rgba=[0.2, 0.5, 0.95, 0.6], contype=0, conaffinity=0,
    )


def _arm_state(variant: str, joints, ranges: tuple[tuple[str, float, float], ...] = ()) -> config.Component:
    """Joint angles and velocities; it also carries the arm's spec into the scene (with `ranges`, see `scene.arm`)."""
    return config.Component(
        reaf_torch.ArticulatedDevice, joint_names=[P + j for j in joints], measurements=["joint_pos", "joint_vel"],
    ).attach(functools.partial(scene.arm, variant, ranges=ranges), prefix=P)


def _device_processors(joints, dr: bool, velocity: tuple | None = None) -> dict[str, config.Component]:
    """Substep processing of the joint targets, in order: (DR) command delay, (with `velocity` = (low, high)) the
    action as joint speeds, under DASH_DEADZONE, integrated into targets within those bounds, then the driver's ramp,
    under each joint's own caps (wrist_roll's acceleration differs)."""
    caps = actuator.session_caps(joints=joints)
    ramp = config.Component(
        RampCommands, key="arm/ctrl", joints=[P + j for j in joints], kp=[C.KP[j] for j in joints],
        kd=[C.KD[j] for j in joints], speed=caps.speed.tolist(), accel=caps.accel.tolist(),
        deadband=DEADBAND if dr else None,
    )
    out = {}
    if dr:
        out["delay"] = config.Component(reaf_torch.StochasticSubstepCommands, keys="arm/ctrl", delay=ACTION_DELAY)
    if velocity is not None:
        low, high = velocity
        out["velocity"] = config.Component(
            VelocityTargets, key="arm/ctrl", joints=[P + j for j in joints], speed=caps.speed.tolist(),
            low=np.asarray(low, float).tolist(), high=np.asarray(high, float).tolist(), deadzone=DASH_DEADZONE,
        )
    out["ramp"] = ramp
    return out


DAMPING_RANGE = (0.0, 0.5)  # N*m*s/rad, M1's joint damping for the DRIVEN joints (docs/methods.md)
FRICTION_RANGE = (0.0, 0.3)  # N*m, M1's Coulomb friction for the DRIVEN joints


def _randomization(joints=C.DRIVEN) -> dict[str, config.Component]:
    """M1's model randomization, redrawn every episode (docs/methods.md), for the controlled `joints`.

    The damping and friction ranges are absolute, sized for the DRIVEN joints' 3.2-6.8 N*m caps. A wrist joint's are
    scaled by its cap over base_yaw's (x 0.51 for forearm_roll and wrist_pitch, x 0.09 for wrist_roll), or 0.3 N*m of
    friction would stall wrist_roll. The jaws get none until E0 on the gripper.
    """
    arm = rf"{re.escape(P)}.*"

    def field(name, dist, pattern=arm):
        return config.Term(model_randomization.randomize_field, field=name, pattern=pattern, noise=dist, trigger="reset")

    terms = {
        "body_mass": field("body_mass", noise.uniform(0.8, 1.2, op="scale")),
        "body_ipos": field("body_ipos", noise.uniform(-0.005, 0.005)),
        "dof_armature": field("dof_armature", noise.uniform(0.5, 2.0, op="scale")),
        "actuator_gains": config.Term(
            model_randomization.randomize_actuator_gains, pattern=arm, kp_noise=noise.uniform(0.7, 1.3, op="scale"),
            kd_noise=noise.uniform(0.7, 1.3, op="scale"), trigger="reset",
        ),
    }
    driven = tuple(P + j for j in joints if j in C.DRIVEN)
    if driven:
        terms["dof_damping"] = field("dof_damping", noise.uniform(*DAMPING_RANGE, op="replace"), driven)
        terms["dof_frictionloss"] = field("dof_frictionloss", noise.uniform(*FRICTION_RANGE, op="replace"), driven)
    for j in joints:
        if j in C.DRIVEN or j in C.GRIPPER:
            continue
        k = C.TORQUE_CAP[j] / C.TORQUE_CAP["base_yaw"]
        damping, friction = [x * k for x in DAMPING_RANGE], [x * k for x in FRICTION_RANGE]
        terms[f"dof_damping/{j}"] = field("dof_damping", noise.uniform(*damping, op="replace"), (P + j,))
        terms[f"dof_frictionloss/{j}"] = field("dof_frictionloss", noise.uniform(*friction, op="replace"), (P + j,))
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
    caps = actuator.session_caps(joints=(joint,))
    others = {P + j: (P + j, HOLD_POSE.get(j, 0.0)) for j in joints if j != joint}

    devices = {
        "arm_state": _arm_state(variant, [joint]),
        "arm": config.Component(reaf_torch.ActuatorDevice, targets=[P + joint]),
        "reference": config.Component(
            ReferenceDevice, joint=P + joint, hold=others, low=low, high=high, speed=float(caps.speed[0]),
            accel=float(caps.accel[0]),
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
        resetters=_randomization(joints) if dr else {},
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


def reach_env(
    variant: str = C.DEFAULT_VARIANT, dr: bool = False, resample: tuple[float, float] = (2.0, 4.0),
    episode_seconds: float = EPISODE_SECONDS,
) -> config.Environment:
    """The tip goes to a target; the target moves every `resample` s (2-4 in training). Every target is the tip of a
    holdable pose.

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
            tips=tips.tolist(), resample=resample,
        ),
        **(_randomization(joints) if dr else {}),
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
        episode_length_secs=episode_seconds,
    )


# ---- ArmReachPose -----------------------------------------------------------------------------------------------

# The pose reach drives every joint but the gripper's, on the "all" arm. The jaw's motor holds it at 0, half open: a
# reach has nothing to grasp, and the sim has no contacts. [DESIGN]
POSE_VARIANT = "all"
POSE_JOINTS = C.DRIVEN + C.WRIST
# The pose reward scores position and orientation on one scale: 1 rad of orientation error counts as POSE_SCALE of
# position error. 10 cm per rad, so 1 cm ~ 5.7 deg, about what turning the wrist does to the tip 12 cm out. [DESIGN]
POSE_SCALE = 0.10  # m per rad
ORIENT_SIGMA = (1.0, 0.3, 0.1)  # rad, the orientation kernels: 57, 17 and 5.7 deg. [DESIGN]
REACH_SIGMA = tuple(POSE_SCALE * s for s in ORIENT_SIGMA)  # m, the position kernels: 10, 3 and 1 cm
ORIENT_LINEAR = 0.5  # reward per rad of orientation error, a penalty: improving the angle always pays. [DESIGN]
REACH_LINEAR = ORIENT_LINEAR / POSE_SCALE  # per m of position error: 5
# The reward designs (docs/sim.md, "ArmReachPose"), chosen with `--env_overrides='{"reward": "<name>"}'`. The new
# two have the same best total, 6 per step.
# - "v2": v2's, kept as it was trained. Three orientation kernels and the linear term, but only two position kernels
#   (10, 2 cm) and no linear term, so a best total of 5. It learned orientation and gave up position.
# - "symmetric": three kernels and a linear term each, on the one scale.
# - "joint": a coarse kernel and a linear term each, while the finer kernels score position and orientation together
#   (their product), so that neither pays alone.
POSE_REWARDS = ("v2", "symmetric", "joint")
# [DESIGN] The v3 sweep's winner (Nov 18, docs/sim.md): 12.4 mm / 6.4 deg settled, against "joint" 13.1 mm / 8.5 deg
# and v1's policy fine-tuned with "symmetric" 14.7 mm / 8.0 deg (seed 0, nominal).
POSE_REWARD = "symmetric"
# How long a pose target stays put, s. A move between two bank poses takes a median 2.9 s at the session caps and
# 19 % take over 4 s (the wrist's rolls span 332 deg), so ArmReach3's 2-4 s left many targets out of reach. [DESIGN]
POSE_RESAMPLE = (4.0, 7.0)

# ArmReachPoseDash: the pose reach under the real arm's rules (docs/project-log.md D10, P2), the policy that runs on the arm.
# - Every joint inside the dashboard's saved Min / Max, as well as the URDF's range. The real arm's preset lies past
#   the URDF's placeholder range on two joints (the shoulder at URDF -134.4 against -120, wrist_roll at 178.9 against
#   +-166), so those take the dashboard's range in place of the URDF's, in the sim's model too. [DESIGN]
DASH_WIDEN = ("shoulder_pitch", "wrist_roll")
# - wrist_roll's targets within this of its preset: the every-joint set's +-70, since at +100 the gripper came within
#   9 mm of the forearm (simgap.record.trajectories). [DESIGN]
WRIST_ROLL_SPAN = math.radians(70.0)
# - Targets are holdable and clear: 5 cm off the table, 1 cm between parts (simgap.sim.clearance). Building one takes
#   about 25 ms (Dec 8), so the bank is half ArmReachPose's.
DASH_BANK_SIZE = 2048
# - At the dashboard's speeds (15 deg/s on the driven joints, 30 on the wrist) a move between bank poses takes a
#   median 6.6 s, 9.4 s at the 90th percentile and 12 s at most (Dec 8, from the trapezoid at `session_caps`), and from
#   the preset about the same. So a target stays 10-14 s, and an episode holds two or three. [DESIGN]
DASH_RESAMPLE = (10.0, 14.0)
DASH_EPISODE_SECONDS = 30.0
# - This share of episodes starts at the dashboard's preset, where the real arm parks; the rest at bank poses. [DESIGN]
DASH_START_SHARE = 0.5
# - Against wiggle. ArmReachPose-DR's policy (pose3_sym_dr_s0), on the arm model and caps it was trained on (robotic-arm
#   8092565, 60 deg/s), settles its tip 15 mm from the target (median) yet still moves its joints at 14 deg/s over the
#   2 s before each reading (`simgap.sim.evaluate`, Dec 8): it chatters in place. A first try (absolute targets through
#   a 0.1 s low-pass, the action-rate penalty -0.5, a joint-speed cost of -2 near the target) still chattered at
#   9-11 deg/s, reversing about 3 times a second, 3 cm from the target (posedash_dr_s0, Dec 8). So:
#   1. The action is each joint's speed, as a share of its dashboard speed (`components.VelocityTargets`): 0 holds
#      the target still. The real arm's loop integrates it the same way (P4).
#   2. Changing the action costs DASH_ACTION_RATE per unit^2 (ArmReachPose: -0.01).
#   3. Joint speed costs STILL_WEIGHT per (rad/s)^2, weighted by how close the tip is to its target (the middle
#      position and orientation kernels: 3 cm, 17 deg). At -20 (posedash_v2, Dec 8) the speed action cut the wiggle
#      to 4.7 deg/s but the policy hovered 7 cm from its targets: exploration noise moves the arm, so near the target
#      always cost, and every run plateaued by iteration 500. Back to -2. [DESIGN]
#   4. A speed action under DASH_DEADZONE counts as 0 (`VelocityTargets`), here and on the arm. With speed actions
#      alone (v3, Dec 8) the arm still went back and forth at a median 5.8 deg/s, reversing 1.7 times a second: the
#      driver's gentle ramp makes small corrections land late and overshoot. Under the dead zone a move is at least
#      a fifth of the dashboard's speed, and holding still is the default for anything smaller. [DESIGN]
DASH_ACTION_RATE = -0.5
STILL_WEIGHT = -2.0
DASH_DEADZONE = 0.2
# - ArmReachPoseDash10: the same task with the policy deciding every DASH_SLOW_DT instead of every POLICY_DT, so the
#   driver's ramp has time to settle between decisions. Trained alongside ArmReachPoseDash to see which wiggles
#   less (Dec 8). [DESIGN]
DASH_SLOW_DT = 0.1


def decide_every(env_id: str) -> tuple[str, int]:
    """The POLICY_DT task an env id's policy runs in for evaluation and film, and how many of its steps each action
    is held: ArmReachPoseDash10 is ArmReachPoseDash with every action held DASH_SLOW_DT. Held over its steps, an
    action does what the slower task's one step does (the speed, the ramp and DR's delay all act per substep)."""
    if env_id.startswith("ArmReachPoseDash10"):
        return env_id.replace("ArmReachPoseDash10", "ArmReachPoseDash"), round(DASH_SLOW_DT / C.POLICY_DT)
    return env_id, 1


def dash_ranges() -> tuple[tuple[str, float, float], ...]:
    """The sim's own range for each DASH_WIDEN joint: the dashboard's whole Min / Max, in URDF radians."""
    low, high = actuator.dashboard_range(DASH_WIDEN)
    return tuple((j, float(a), float(b)) for j, a, b in zip(DASH_WIDEN, low, high, strict=True))


def dash_bounds() -> tuple[np.ndarray, np.ndarray]:
    """Where ArmReachPoseDash's targets and actions may put each of POSE_JOINTS: inside the dashboard's Min / Max and
    the URDF's range (the dashboard's alone for DASH_WIDEN), base_yaw within BASE_YAW_SPAN, wrist_roll within
    WRIST_ROLL_SPAN of its preset, JOINT_MARGIN clear of every edge."""
    joints = list(POSE_JOINTS)
    m = scene.arm(POSE_VARIANT).compile()
    low, high = actuator.dashboard_range(joints)
    for i, j in enumerate(joints):
        if j not in DASH_WIDEN:
            low[i], high[i] = max(low[i], m.joint(j).range[0]), min(high[i], m.joint(j).range[1])
    i = joints.index("base_yaw")
    low[i], high[i] = max(low[i], -BASE_YAW_SPAN), min(high[i], BASE_YAW_SPAN)
    i = joints.index("wrist_roll")
    (roll,) = actuator.preset(("wrist_roll",))
    low[i], high[i] = max(low[i], roll - WRIST_ROLL_SPAN), min(high[i], roll + WRIST_ROLL_SPAN)
    return low + JOINT_MARGIN, high - JOINT_MARGIN


@functools.cache
def pose_dash_bank(size: int = DASH_BANK_SIZE, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`size` random poses of POSE_JOINTS inside `dash_bounds`, holdable and clear (`clearance.Reading.problem`), with
    the tip's position and orientation in each, as `pose_bank`."""
    m = scene.arm(POSE_VARIANT).compile()
    d = mujoco.MjData(m)
    low, high = dash_bounds()
    clear = clearance.Clearance(moving=POSE_JOINTS, slack_deg=0.0)
    rng = np.random.default_rng(seed)
    poses, tips, quats = [], [], []
    for _ in range(50 * size):
        q = rng.uniform(low, high)
        if not actuator.holdable(m, q, data=d, joints=POSE_JOINTS):  # leaves d at q, forward-computed
            continue
        if clear.measure(dict(zip(POSE_JOINTS, q, strict=True))).problem() is not None:
            continue
        site = d.site(scene.TIP_SITE)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, site.xmat)
        poses.append(q)
        tips.append(site.xpos.copy())
        quats.append(quat)
        if len(poses) == size:
            return np.array(poses), np.array(tips), np.array(quats)
    raise RuntimeError(f"only {len(poses)} holdable, clear poses in {50 * size} draws")


def _rotation(features, key: str) -> torch.Tensor:
    """A feature as rotation matrices (nworld, 3, 3): a quaternion (w, x, y, z), or a row-major xmat."""
    x = features[key]
    return reaf_torch.math.quat_to_matrix(x) if x.shape[-1] == 4 else x.reshape(-1, 3, 3)


def _rot6d(features, *, key: str) -> torch.Tensor:
    """An orientation as its frame's x and y axes in the world (6), which is continuous, unlike Euler angles."""
    r = _rotation(features, key)
    return torch.cat([r[..., :, 0], r[..., :, 1]], dim=-1)


def _rot_error6d(features, *, a: str, b: str) -> torch.Tensor:
    """The rotation from frame b to frame a, R_a R_b^T, in the world, as two axes (6). Identity when they agree."""
    r = _rotation(features, a) @ _rotation(features, b).transpose(-1, -2)
    return torch.cat([r[..., :, 0], r[..., :, 1]], dim=-1)


def _angle_between(features, *, a: str, b: str) -> torch.Tensor:
    """The angle of the rotation between frames a and b, in rad (0 to pi). atan2 keeps it accurate near 0."""
    r = _rotation(features, b).transpose(-1, -2) @ _rotation(features, a)
    cos = (r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0
    vee = torch.stack([r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]], dim=-1)
    return torch.atan2(torch.linalg.norm(vee, dim=-1) / 2.0, cos)


def _angle_closeness(features, *, a: str, b: str, sigma: float) -> torch.Tensor:
    return torch.exp(-(_angle_between(features, a=a, b=b) ** 2) / sigma**2)


def _angle_deg(features, *, a: str, b: str) -> torch.Tensor:
    return torch.rad2deg(_angle_between(features, a=a, b=b))


def _pose_closeness(features, *, pos_a: str, pos_b: str, rot_a: str, rot_b: str, sigma_pos: float,
                    sigma_rot: float) -> torch.Tensor:
    """Position and orientation closeness together: high only when both are close."""
    return _closeness(features, a=pos_a, b=pos_b, sigma=sigma_pos) * _angle_closeness(
        features, a=rot_a, b=rot_b, sigma=sigma_rot
    )


def _still_near_target(features, *, qd: str, pos_a: str, pos_b: str, rot_a: str, rot_b: str, sigma_pos: float,
                      sigma_rot: float) -> torch.Tensor:
    """The joints' squared speed, (rad/s)^2 summed, weighted by how close the tip is to its target in position and
    orientation together: moving on the target costs, moving toward it barely does."""
    near = _pose_closeness(features, pos_a=pos_a, pos_b=pos_b, rot_a=rot_a, rot_b=rot_b, sigma_pos=sigma_pos,
                           sigma_rot=sigma_rot)
    return (_get(features, qd) ** 2).sum(-1) * near


def _pose_rewards(design: str, *, target: str, tip: str, target_rot: str, tip_rot: str) -> dict[str, config.Reward]:
    """The position and orientation terms of one of POSE_REWARDS."""

    def pos(sigma, weight=1.0):
        return config.Reward(_closeness, a=target, b=tip, sigma=sigma, weight=weight)

    def rot(sigma, weight=1.0):
        return config.Reward(_angle_closeness, a=target_rot, b=tip_rot, sigma=sigma, weight=weight)

    def both(sigma_pos, sigma_rot, weight=2.0):
        return config.Reward(_pose_closeness, pos_a=target, pos_b=tip, rot_a=target_rot, rot_b=tip_rot,
                             sigma_pos=sigma_pos, sigma_rot=sigma_rot, weight=weight)

    orient_error = config.Reward(_angle_between, a=target_rot, b=tip_rot, weight=-ORIENT_LINEAR)
    reach_error = config.Reward(_distance, a=target, b=tip, weight=-REACH_LINEAR)
    (p_coarse, p_mid, p_fine), (o_coarse, o_mid, o_fine) = REACH_SIGMA, ORIENT_SIGMA
    if design == "v2":
        return {"reach": pos(0.10), "reach_fine": pos(0.02), "orient": rot(o_coarse), "orient_mid": rot(o_mid),
                "orient_fine": rot(o_fine), "orient_error": orient_error}
    if design == "symmetric":
        return {"reach": pos(p_coarse), "reach_mid": pos(p_mid), "reach_fine": pos(p_fine), "orient": rot(o_coarse),
                "orient_mid": rot(o_mid), "orient_fine": rot(o_fine), "reach_error": reach_error,
                "orient_error": orient_error}
    if design == "joint":
        return {"reach": pos(p_coarse), "orient": rot(o_coarse), "pose_mid": both(p_mid, o_mid),
                "pose_fine": both(p_fine, o_fine), "reach_error": reach_error, "orient_error": orient_error}
    raise ValueError(f"reward must be one of {POSE_REWARDS}, not {design!r}")


@functools.cache
def pose_bank(size: int = 4096, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`size` random holdable poses of POSE_JOINTS on the "all" arm, with the tip's position and orientation in each.

    Orientations are (w, x, y, z) quaternions of the tip site, whose z axis points out of the gripper along
    wrist_roll's axis. The gripper is at 0, as `pose_env` holds it.
    """
    m = scene.arm(POSE_VARIANT).compile()
    d = mujoco.MjData(m)
    low, high = _joint_bounds(POSE_VARIANT, POSE_JOINTS)
    rng = np.random.default_rng(seed)
    poses, tips, quats = [], [], []
    for _ in range(50 * size):
        q = rng.uniform(low, high)
        if actuator.holdable(m, q, data=d, joints=POSE_JOINTS):  # leaves d at q, forward-computed
            site = d.site(scene.TIP_SITE)
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, site.xmat)
            poses.append(q)
            tips.append(site.xpos.copy())
            quats.append(quat)
            if len(poses) == size:
                return np.array(poses), np.array(tips), np.array(quats)
    raise RuntimeError(f"only {len(poses)} holdable poses in {50 * size} draws")


def pose_env(
    dr: bool = False, resample: tuple[float, float] = POSE_RESAMPLE, reward: str = POSE_REWARD,
    episode_seconds: float = EPISODE_SECONDS,
) -> config.Environment:
    """The tip goes to a target position and orientation; the target moves every `resample` s (POSE_RESAMPLE).

    Every target is the tip's pose in a holdable pose of POSE_JOINTS, so it is reachable. Six joints for a six-number
    target: base_yaw, shoulder and elbow place the wrist, and the wrist sets the gripper's direction and its roll about
    it. Observation: joint angles and velocities, the tip-to-target vector, the target, the target's orientation, the
    rotation still to go, the last action. Action: absolute joint targets within `_joint_bounds`. Reward: the
    position and orientation terms of `reward` (one of POSE_REWARDS), minus ArmReach3's penalties.
    """
    return _pose_env(dr, resample, reward, episode_seconds, dashboard=False)


def pose_dash_env(
    dr: bool = False, resample: tuple[float, float] = DASH_RESAMPLE, reward: str = POSE_REWARD,
    episode_seconds: float = DASH_EPISODE_SECONDS, bank_size: int = DASH_BANK_SIZE,
    start_share: float = DASH_START_SHARE, policy_dt: float = C.POLICY_DT, still_weight: float = STILL_WEIGHT,
    still_sigma: tuple[float, float] = (REACH_SIGMA[1], ORIENT_SIGMA[1]),
) -> config.Environment:
    """`pose_env` under the real arm's rules (docs/project-log.md P2), for the policy that runs on the arm.

    The same observation as `pose_env`, but the action is each joint's speed (`components.VelocityTargets`), not its
    target. What else changes (the DASH_ constants): targets within `dash_bounds`, DASH_WIDEN joints on the
    dashboard's range in the sim's model too, targets also clear of the table and the arm (`pose_dash_bank`), longer
    holds and episodes, start_share of episodes from the dashboard's preset, and the wiggle penalties.
    still_weight: the cost of joint speed near the target (STILL_WEIGHT; a stronger one for P7's calmer fine-tunes).
    still_sigma: how near counts as near for that cost, (m, rad): the middle position and orientation kernels (3 cm,
    17 deg). P7's fine-tunes with the delta model settle 4-7 cm off, where those barely reach.
    """
    return _pose_env(dr, resample, reward, episode_seconds, dashboard=True, bank_size=bank_size,
                     start_share=start_share, policy_dt=policy_dt, still_weight=still_weight, still_sigma=still_sigma)


def _pose_env(
    dr: bool, resample: tuple[float, float], reward: str, episode_seconds: float, *, dashboard: bool,
    bank_size: int = DASH_BANK_SIZE, start_share: float = 0.0, policy_dt: float = C.POLICY_DT,
    still_weight: float = STILL_WEIGHT, still_sigma: tuple[float, float] = (REACH_SIGMA[1], ORIENT_SIGMA[1]),
) -> config.Environment:
    joints = POSE_JOINTS
    n = len(joints)
    if dashboard:
        poses, tips, quats = pose_dash_bank(bank_size)
        low, high = dash_bounds()
        ranges, starts = dash_ranges(), [actuator.preset(joints).tolist()]
    else:
        poses, tips, quats = pose_bank()
        low, high = _joint_bounds(POSE_VARIANT, joints)
        ranges, starts = (), None
    devices = {
        "arm_state": _arm_state(POSE_VARIANT, joints, ranges),
        "arm": config.Component(reaf_torch.ActuatorDevice, targets=[P + j for j in joints]),
        "tip": config.Component(reaf_torch.SiteDevice, site_name=P + scene.TIP_SITE),
        "target": config.Component(reaf_torch.MocapDevice, body_name="target"),
        "load": config.Component(
            reaf_torch.MeasurementDevice,
            measurements={
                "gravity": config.Term(_gravity_load, output_shape=(n,), dofs=_dofs_in_scene(POSE_VARIANT, joints))
            },
        ),
    }
    q, qd = "arm_state/joint_pos", "arm_state/joint_vel"
    tip, tip_rot, target, target_rot = "tip/xpos", "tip/xmat", "target/mocap_pos", "target/mocap_quat"
    observations = {
        "joint_pos": _angle(config.Obs(q), dr).configure(output_shape=(n,)),
        "joint_vel": config.Obs(qd).configure(output_shape=(n,)),
        "tip_to_target": config.Obs(_difference, a=target, b=tip).configure(output_shape=(3,)),
        "target": config.Obs(target).configure(output_shape=(3,)),
        "target_rot": config.Obs(_rot6d, key=target_rot).configure(output_shape=(6,)),
        "rot_to_target": config.Obs(_rot_error6d, a=target_rot, b=tip_rot).configure(output_shape=(6,)),
        "last_action": config.Obs("actions").configure(output_shape=(n,)),
    }
    caps = [C.TORQUE_CAP[j] for j in joints]
    rewards = {
        **_pose_rewards(reward, target=target, tip=tip, target_rot=target_rot, tip_rot=tip_rot),
        "hold_margin": config.Reward(_over_hold_margin, caps=caps, weight=-5.0),
        "below_table": config.Reward(_below_table, weight=-50.0),
        "action_rate": config.Reward(_action_rate, weight=DASH_ACTION_RATE if dashboard else -0.01),
    }
    if dashboard:
        rewards["still"] = config.Reward(
            _still_near_target, qd=qd, pos_a=target, pos_b=tip, rot_a=target_rot, rot_b=tip_rot,
            sigma_pos=float(still_sigma[0]), sigma_rot=float(still_sigma[1]), weight=still_weight,
        )
    metrics = {
        "distance": config.Metric(_distance, a=target, b=tip, reduce="last"),
        "angle_deg": config.Metric(_angle_deg, a=target_rot, b=tip_rot, reduce="last"),
        "hold_margin": config.Metric(_over_hold_margin, caps=caps, reduce="mean"),
    }
    resetters = {
        "reach": config.Component(
            ReachResetter, joints=[P + j for j in joints], actuators=[P + j for j in joints], poses=poses.tolist(),
            tips=tips.tolist(), quats=quats.tolist(), resample=resample, starts=starts, start_share=start_share,
        ),
        **(_randomization(joints) if dr else {}),
    }
    return config.Environment(
        base_scene=_base_scene(target=True, target_axes=True),
        device_layer=config.DeviceLayer(
            devices=devices, command_processors=_device_processors(joints, dr, (low, high) if dashboard else None),
        ),
        task_layer=config.TaskLayer(
            rewards=rewards, metrics=metrics, command_feature_producers=_action_history(n),
            # The dashboard task's action is a speed in [-1, 1]; VelocityTargets turns it into targets.
            command_processors=_absolute_actions([-1.0] * n, [1.0] * n) if dashboard else _absolute_actions(low, high),
        ),
        observation_adapter={"policy": config.ObsGroup(terms=observations, enable_noise=dr)},
        resetters=resetters,
        sim=_sim(policy_dt),
        episode_length_secs=episode_seconds,
    )
